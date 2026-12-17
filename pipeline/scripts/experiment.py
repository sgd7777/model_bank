"""Run requirement prediction or an audited document-to-classifier experiment."""
from argparse import ArgumentParser
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from effort_predictor.cli import main as run
from effort_predictor.common import write_json
from effort_predictor.parsing import SUPPORTED_DOCUMENT_SUFFIXES


def repository_path(value):
    path = Path(value)
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def start_run(path):
    if path.exists() and (not path.is_dir() or any(path.iterdir())):
        raise ValueError(f"请选择新的输出目录，当前路径已有内容。{path}")
    path.mkdir(parents=True, exist_ok=True)


def prediction(args):
    output = repository_path(args.output)
    options = ["--extractor", args.extractor, "--system-id", args.system_id]
    for option, value in (("--config", args.config), ("--model-dir", args.model_dir), ("--as-of", args.as_of)):
        if value:
            options.extend([option, value])
    if args.document:
        document = repository_path(args.document)
        if not document.is_file() or document.suffix.lower() not in SUPPORTED_DOCUMENT_SUFFIXES:
            raise ValueError(f"请输入存在且受支持的需求文件。{document}")
        start_run(output)
        return run(["predict", "--document", str(document), "--output", str(output), *options])

    source = repository_path(args.documents_dir)
    if not source.is_dir():
        raise ValueError(f"输入文件夹不存在。{source}")
    if output == source or source in output.parents:
        raise ValueError("批量预测输出应放到输入文件夹之外。")
    files = sorted((p for p in source.rglob("*") if p.is_file() and not p.name.startswith("~$")), key=str)
    supported = [p for p in files if p.suffix.lower() in SUPPORTED_DOCUMENT_SUFFIXES]
    skipped = [p.relative_to(source).as_posix() for p in files if p.suffix.lower() not in SUPPORTED_DOCUMENT_SUFFIXES]
    if not supported:
        raise ValueError("文件夹没有受支持的需求文档。")
    start_run(output)
    entries = []
    for index, path in enumerate(supported, 1):
        requirement_id = f"BATCH-{index:05d}"
        code = run(["predict", "--document", str(path), "--output", str(output / requirement_id),
                    "--requirement-id", requirement_id, *options])
        entries.append({"document": path.relative_to(source).as_posix(), "output": requirement_id,
                        "status": "complete" if code == 0 else "failed"})
        write_json(output / "batch_index.json", {"documents": entries, "unsupported_files": skipped})
    return 2 if any(entry["status"] == "failed" for entry in entries) else 0


def train_and_test(args):
    output = repository_path(args.output)
    for path in (args.manifest, args.labels):
        if not repository_path(path).is_file():
            raise ValueError(f"台账或工时标签文件不存在。{path}")
    start_run(output)
    prepared = str(output / "prepared" / "requirements.jsonl")
    splits = output / "splits"
    model = str(output / "model")
    config = ["--config", args.config] if args.config else []
    commands = {
        "prepare": ["prepare", "--manifest", args.manifest, "--labels", args.labels, "--extractor", args.extractor,
                    "--output", prepared, "--artifact-dir", str(output / "extractions"), *config],
        "split": ["split", "--data", prepared, "--train-end", args.train_end,
                  "--validation-end", args.validation_end, "--output", str(splits)],
        "train": ["train", "--split-dir", str(splits), "--backend", args.backend, "--model-dir", model, *config],
    }
    for partition in ("validation", "test"):
        commands[partition] = [
            "evaluate", "--partition", partition, "--data", str(splits / partition / "requirements.jsonl"),
            "--model-dir", model, "--output", str(output / "metrics" / f"{partition}.json"),
        ]
    stages = {}
    for stage, command in commands.items():
        code = run(command)
        stages[stage] = "complete" if code == 0 else "failed"
        write_json(output / "workflow_status.json", stages)
        if code:
            return code
    return 0


def main():
    parser = ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    predict = subcommands.add_parser("predict", help="处理一份文档或一个文档目录")
    sources = predict.add_mutually_exclusive_group(required=True)
    sources.add_argument("--document")
    sources.add_argument("--documents-dir", help="递归读取受支持的文档")
    predict.add_argument("--system-id", default="unknown")
    predict.add_argument("--model-dir")
    predict.add_argument("--as-of")
    training = subcommands.add_parser("train-test", help="从台账和独立工时标签运行训练、验证和测试")
    for option in ("manifest", "labels", "train-end", "validation-end"):
        training.add_argument(f"--{option}", required=True)
    training.add_argument("--backend", choices=("catboost", "logistic"), default="catboost")
    for command in (predict, training):
        command.add_argument("--extractor", choices=("rules", "qwen-local", "openai-local"), default="rules")
        command.add_argument("--config")
        command.add_argument("--output", required=True)
    args = parser.parse_args()
    try:
        return prediction(args) if args.command == "predict" else train_and_test(args)
    except (OSError, ValueError) as error:
        print(f"实验无法运行。{error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
