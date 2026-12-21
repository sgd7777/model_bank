"""Run the offline LLM and the independent research stages."""
import argparse
import json
import os
from pathlib import Path
import sys

from .common import ROOT, read_json, read_jsonl, write_json, write_jsonl
from .offline_models import OfflineModels, doctor
from .parsing import SUPPORTED_DOCUMENT_SUFFIXES

DEFAULT = ROOT / "configs/research.json"


def parser():
    cli = argparse.ArgumentParser(prog="run.py research")
    cli.add_argument("--config", type=Path, default=DEFAULT)
    sub = cli.add_subparsers(dest="action", required=True)
    for action in ("doctor", "smoke", "build-corpus", "search", "plan", "extract", "feature-schema",
                   "score-extraction", "score-retrieval", "train", "predict", "evaluate"):
        cmd = sub.add_parser(action)
        cmd.add_argument("--output", type=Path)
        if action in ("doctor", "smoke", "search", "extract"):
            cmd.add_argument("--weights", type=Path)
        if action in ("plan", "extract"):
            group = cmd.add_mutually_exclusive_group()
            group.add_argument("--document", type=Path, help="只读取指定的一份需求文档")
            group.add_argument("--documents", type=Path, help="读取目录第一层中的所有支持文档")
        if action == "extract":
            cmd.add_argument("--mode", choices=("plain", "prior", "rag"), default="prior")
            cmd.add_argument("--stability", action="store_true", help="同一文档运行多种子稳定性测试")
        if action == "smoke":
            cmd.add_argument("--document", type=Path, required=True)
        if action in ("build-corpus", "search", "extract", "plan"):
            cmd.add_argument("--corpus", type=Path)
        if action == "plan":
            cmd.add_argument("--retrieve", action="store_true",
                             help="使用 BM25 预览个贷检索和证据块，无需加载模型")
            cmd.add_argument("--show-blocks", action="store_true",
                             help="在本地输出中列出每个分片的脱敏正文、位置和候选检索词")
        if action == "build-corpus":
            cmd.add_argument("--root", type=Path, action="append", required=True)
        if action == "search":
            cmd.add_argument("--query", required=True)
            cmd.add_argument("--hybrid", action="store_true")
            cmd.add_argument("--k", type=int, default=4)
        if action in ("score-extraction", "score-retrieval", "train", "predict", "evaluate"):
            cmd.add_argument("--results", type=Path, required=True)
        if action == "score-extraction":
            cmd.add_argument("--gold", type=Path, required=True)
        if action in ("train", "evaluate"):
            cmd.add_argument("--labels", type=Path, required=True)
            cmd.add_argument("--partitions", type=Path, required=True)
        if action in ("train", "predict", "evaluate"):
            cmd.add_argument("--model-dir", type=Path, required=True)
    return cli


def _paths(args, config):
    if args.document:
        files = [args.document]
    else:
        folder = args.documents or ROOT / config["document_dir"]
        files = sorted(f for f in folder.iterdir() if f.is_file()
                       and f.suffix.lower() in SUPPORTED_DOCUMENT_SUFFIXES and not f.name.startswith("~$"))
    if not files or len(files) != len({f.stem.casefold() for f in files}):
        raise ValueError("需求目录无可解析文档，或有重复的需求编号。")
    return files


def _audited_labels(labels_path, partitions_path):
    import csv

    def load(path):
        with path.open(encoding="utf-8-sig", newline="") as stream:
            values = list(csv.DictReader(stream))
        rows = {r["request_id"]: r for r in values}
        if not rows or len(rows) != len(values):
            raise ValueError("标签或分区表为空，或存在重复需求编号。")
        return rows

    labels = load(labels_path)
    splits = load(partitions_path)
    if set(labels) != set(splits):
        raise ValueError("标签和分区表的需求编号必须对应。")
    fields = ("family_id", "split", "label_kind", "scope_version", "label_quality")
    return [{**row, **{f: splits[key][f] for f in fields}} for key, row in labels.items()]


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        config = read_json(args.config)
        action = args.action
        out = args.output or ROOT / config["output_dir"] / (action + ".json")
        weights = getattr(args, "weights", None) or Path(os.environ.get("MODEL_WEIGHTS_ROOT", config["model_weights_root"]))
        corpus = getattr(args, "corpus", None) or ROOT / config["corpus_dir"]
        if action == "feature-schema":
            from .research_pipeline import describe_feature_schema
            result = describe_feature_schema()
        elif action == "doctor":
            result = doctor(weights)
        elif action == "smoke":
            from .research_pipeline import prepare
            parts, _, _, _ = prepare(args.document)
            text = "\n".join(b["text"] for b in parts[0]["blocks"])[:450]
            result = OfflineModels(weights).smoke(text)
        elif action == "build-corpus":
            from .rag_corpus import build_corpus
            result = build_corpus(args.root, corpus)
            result = {k: result[k] for k in ("system_id", "source_count", "chunk_count", "corpus_id")}
        elif action == "search":
            from .rag_retrieval import KnowledgeIndex
            from .research_pipeline import LOAN_ID
            result = KnowledgeIndex(corpus, LOAN_ID, OfflineModels(weights) if args.hybrid else None).search(args.query, args.k)
        elif action in ("plan", "extract"):
            from .research_pipeline import LOAN_ID, extract, prepare, retrieval_log, retrieval_query, retrieve_sections
            files = _paths(args, config)
            if action == "plan":
                result = []
                index = None
                if args.retrieve:
                    from .rag_retrieval import KnowledgeIndex
                    index = KnowledgeIndex(corpus, LOAN_ID)
                for path in files:
                    parts, issues, audit, fingerprint = prepare(path)
                    row = {"request_id": path.stem, "parts": len(parts),
                           "loan_parts": sum(p["loan"] for p in parts),
                           "removed_blocks": audit["removed_block_count"],
                           "issues": issues, "content_fingerprint": fingerprint}
                    if args.show_blocks:
                        row["input_parts"] = [
                            {"section": n, "title": part["title"], "loan_scope": part["loan"],
                             "block_count": len(part["blocks"]), "blocks": part["blocks"],
                             "query_preview": retrieval_query(part) if part["loan"] else None}
                            for n, part in enumerate(parts, 1)
                        ]
                    if index is not None:
                        row["retrieval_method"] = "bm25"
                        row["corpus_id"] = index.corpus_id
                        row["retrieval"] = retrieval_log(retrieve_sections(parts, index))
                    result.append(row)
            else:
                models = OfflineModels(weights)
                index = None
                if args.mode == "rag":
                    from .rag_retrieval import KnowledgeIndex
                    index = KnowledgeIndex(corpus, LOAN_ID, models)
                seeds = tuple(config["stability_seeds"]) if args.stability else (config["default_seed"],)
                temperature = config["stability_temperature"] if args.stability else 0.0
                if args.output is None:
                    document = f"-{files[0].stem}" if args.document else ""
                    stability = "-stability" if args.stability else ""
                    out = out.with_name(f"features{document}-{args.mode}{stability}.jsonl")
                result = []
                for path in files:
                    result.append(extract(path, path.stem, models, mode=args.mode, index=index,
                                          seeds=seeds, temperature=temperature))
                    if out.suffix == ".jsonl":
                        write_jsonl(out, result)
        elif action in ("score-extraction", "score-retrieval"):
            from .extraction_metrics import score_extraction, score_retrieval
            rows = read_jsonl(args.results)
            result = score_extraction(rows, read_jsonl(args.gold)) if action == "score-extraction" else score_retrieval(rows)
        else:
            from .day_trees import evaluate_trees, predict_trees, train_trees
            rows = read_jsonl(args.results)
            if action == "predict":
                result = predict_trees(rows, args.model_dir)
            else:
                labels = _audited_labels(args.labels, args.partitions)
                result = (train_trees(rows, labels, args.model_dir) if action == "train"
                          else evaluate_trees(rows, labels, args.model_dir))
        if out.suffix == ".jsonl" and isinstance(result, list):
            write_jsonl(out, result)
        else:
            write_json(out, result)
        if action == "extract":
            print(json.dumps({"count": len(result), "complete": sum(r["complete"] for r in result),
                              "output": str(out)}, ensure_ascii=False))
            return 0 if all(r["complete"] for r in result) else 2
        if action == "search":
            print(json.dumps([{k: r[k] for k in ("chunk_id", "topic", "score")} for r in result], ensure_ascii=False))
        else:
            print(json.dumps({"output": str(out), "ok": result.get("ok", True) if isinstance(result, dict) else True},
                             ensure_ascii=False))
        return 2 if isinstance(result, dict) and result.get("ok") is False else 0
    except (OSError, ValueError, KeyError, RuntimeError, ImportError) as error:
        print(f"research {args.action}: {error}", file=sys.stderr)
        return 2
