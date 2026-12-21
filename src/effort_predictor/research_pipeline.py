"""Evidence-led extraction and reproducible aggregation of candidate features."""
from collections import Counter
from itertools import combinations
import json
from pathlib import Path
import re
from statistics import mean, pstdev

from .common import ROOT, digest, pipeline_fingerprint
from .nesma import FP_WEIGHTS, UNKNOWN_SYSTEM, candidate_ledger
from .parsing import parse_document
from .sanitization import has_label_text, sanitize_document

VERSION = "evidence-v2"
FEATURE_SCHEMA_VERSION = "evidence-counts-v1"
LOAN_ID = "SYS-PL-001"
LOAN = "个人信贷系统"
KIND_COLUMNS = dict(zip(
    "界面 查询 规则 状态 审批 报表 集成 迁移 权限 配置 通知 导出 数据 物理表".split(),
    "ui query rule state approval report integration migration permission config notification export data table".split(),
))
SUMMARY_COLUMNS = (
    "fx_work_count", "fx_direct_system_count", "fx_external_peer_count",
    "fx_unknown_owner_count", "fx_candidate_fp",
)
FEATURE_COLUMNS = (
    *(f"fx_{column}" for column in KIND_COLUMNS.values()),
    *(f"fx_{fp.lower()}" for fp in FP_WEIGHTS),
    *SUMMARY_COLUMNS,
)
ACTIONS = {"新增", "调整", "移除"}
ALIASES = {
    LOAN: LOAN, "个贷系统": LOAN, "个人贷款系统": LOAN, "个人贷款业务系统": LOAN,
    "个人信贷应用": LOAN, "个人信贷": LOAN,
    "小微平台": "小微作业平台", "数字小微作业与管理平台": "小微作业平台",
}
_ITEM_KEYS = {"owner", "kind", "action", "object", "ref", "quote", "fp", "peer"}
_REQUIRED_ITEM_KEYS = _ITEM_KEYS - {"fp", "peer"}
_CHAPTER = re.compile(r"^第\s*(\d+)\s*章")
_SECTION = re.compile(r"^3\.2\.\d+\s+(?!\.)")
_FOREIGN = re.compile(r"^3\.2\.\d+\s*[【\[]([^】\]]+)[】\]]")
_LOAN_TEXT = re.compile(r"个人信贷(?:系统|应用)?|个贷系统|个人贷款(?:业务)?系统")


def prepare(path: Path):
    clean, audit = sanitize_document(parse_document(path))
    blocks = clean["blocks"]
    main = []
    for block in blocks:
        if block["kind"] == "paragraph" and _CHAPTER.match(block["text"]):
            main.append((_CHAPTER.match(block["text"])[1], block["block_id"]))
    # Ignore the table of contents when actual chapter markers exist.
    if any(ch == "3" for ch, _ in main):
        active = False
        selected = []
        for block in blocks:
            chapter = _CHAPTER.match(block["text"]) if block["kind"] == "paragraph" else None
            if chapter:
                if active and chapter[1] != "3":
                    break
                active = chapter[1] == "3"
            if active:
                selected.append(block)
    else:
        selected = blocks
    groups = [[]]
    for block in selected:
        if block["kind"] == "paragraph" and _SECTION.match(block["text"]) and groups[-1]:
            groups.append([])
        groups[-1].append(block)
    if not any(groups):
        raise ValueError("没有可用的需求正文。")
    loan_doc = any(_LOAN_TEXT.search(b["text"]) for b in blocks)
    parts = []
    for group in filter(None, groups):
        title = group[0]["text"]
        scope = _FOREIGN.match(title)
        loan = bool(_LOAN_TEXT.search(scope[1])) if scope else loan_doc
        if title.startswith("第") and len(groups) > 1:
            # Overview provides duplicated scope when detailed functional sections exist.
            continue
        # Keep whole table rows together so field meanings and headings travel together.
        rows = []
        for block in group:
            loc = block["locator"]
            key = (loc.get("table_id"), loc.get("row")) if "table_id" in loc else (block["block_id"],)
            if rows and rows[-1][0] == key:
                rows[-1][1].append(block)
            else:
                rows.append((key, [block]))
        part, size = [], 0
        for _, row in rows:
            length = sum(len(b["text"]) + 30 for b in row)
            if part and size + length > 3500:
                parts.append({"title": title[:180], "loan": loan, "blocks": part})
                part, size = [], 0
            part.extend(row)
            size += length
        if part:
            parts.append({"title": title[:180], "loan": loan, "blocks": part})
    fingerprint = digest(re.sub(r"\s+", "", "\n".join(b["text"] for b in blocks)))
    return parts, clean["issues"], audit, fingerprint


def _text(value, limit):
    if not isinstance(value, str) or not value.strip() or len(value) > limit or has_label_text(value):
        raise ValueError("字段为空、过长或含目标标签。")
    return value.strip()


def _name(value):
    name = _text(value, 48)
    return ALIASES.get(name, name)


def decode(raw, blocks):
    match = re.fullmatch(r"\s*\x60\x60\x60(?:json)?\s*(.*?)\s*\x60\x60\x60\s*", raw, re.S | re.I)
    value = json.loads(match[1] if match else raw)
    if not isinstance(value, dict) or set(value) != {"items"} or not isinstance(value["items"], list):
        raise ValueError("输出必须符合 items JSON 结构。")
    by_id = {b["block_id"]: b["text"] for b in blocks}
    found = []
    for item in value["items"]:
        if not isinstance(item, dict) or not _REQUIRED_ITEM_KEYS <= item.keys():
            missing = sorted(_REQUIRED_ITEM_KEYS - item.keys()) if isinstance(item, dict) else []
            raise ValueError("工作项字段不完整。" + " ".join(missing))
        # Optional judgments are unknown when omitted. Persist only declared fields.
        item = {key: item.get(key) for key in sorted(_ITEM_KEYS)}
        kind = _text(item["kind"], 10)
        action = _text(item["action"], 10)
        ref = _text(item["ref"], 40)
        quote = _text(item["quote"], 380)
        object_name = _text(item["object"], 80)
        fp = None if item["fp"] is None else _text(item["fp"], 3)
        if kind not in KIND_COLUMNS or action not in ACTIONS or (fp is not None and fp not in FP_WEIGHTS):
            raise ValueError("工作项类型、动作或候选功能点非法。")
        if kind == "物理表" and fp is not None:
            raise ValueError("物理表不作为功能点。")
        if ref not in by_id or quote not in by_id[ref]:
            raise ValueError("工作项证据不能在所引正文块中逐字定位。")
        if re.sub(r"\s+", "", object_name.casefold()) not in re.sub(r"\s+", "", quote.casefold()):
            raise ValueError("工作项对象名称必须出现在引用片段中。")
        peer = _name(item["peer"]) if item["peer"] is not None else None
        if peer and kind != "集成":
            raise ValueError("对端系统只用于集成项。")
        found.append({**item, "owner": _name(item["owner"]), "peer": peer,
                      "kind": kind, "action": action, "fp": fp,
                      "ref": ref, "quote": quote, "object": object_name})
    return found


def item_key(item):
    return tuple(item[k] for k in ("owner", "kind", "action", "object", "peer"))


def _merge(items):
    unique = {}
    for item in items:
        key = item_key(item)
        if key in unique and item["fp"] != unique[key]["fp"]:
            unique[key] = {**unique[key], "fp": None}
        else:
            unique.setdefault(key, item)
    return list(unique.values())


def describe_feature_schema():
    return {
        "version": FEATURE_SCHEMA_VERSION,
        "columns": list(FEATURE_COLUMNS),
        "kind_columns": {kind: f"fx_{column}" for kind, column in KIND_COLUMNS.items()},
        "fp_weights": FP_WEIGHTS,
        "value_type": "non_negative_integer",
    }


def validate_feature_values(features):
    if not isinstance(features, dict) or set(features) != set(FEATURE_COLUMNS):
        raise ValueError("特征列与当前 24 列特征契约不一致。")
    if any(type(value) is not int or value < 0 for value in features.values()):
        raise ValueError("特征值必须是非负整数。")
    if sum(features[f"fx_{column}"] for column in KIND_COLUMNS.values()) != features["fx_work_count"]:
        raise ValueError("工作项总数与技术类别计数之和不一致。")
    if features["fx_unknown_owner_count"] > features["fx_work_count"]:
        raise ValueError("归属未知的工作项不能超过工作项总数。")
    weighted = sum(features[f"fx_{fp.lower()}"] * weight for fp, weight in FP_WEIGHTS.items())
    if weighted != features["fx_candidate_fp"]:
        raise ValueError("候选功能点加权分与五类计数不一致。")


def feature_values(items, *, nesma=None):
    nesma = candidate_ledger(items) if nesma is None else nesma
    kinds = Counter(item["kind"] for item in items)
    direct = {item["owner"] for item in items if item["owner"] != UNKNOWN_SYSTEM}
    peers = {item["peer"] for item in items if item["peer"] and item["peer"] != UNKNOWN_SYSTEM}
    features = {f"fx_{k}": kinds[c] for c, k in KIND_COLUMNS.items()}
    features.update({f"fx_{kind.lower()}": count for kind, count in nesma["counts"].items()})
    features.update(fx_work_count=len(items), fx_direct_system_count=len(direct),
                    fx_external_peer_count=len(peers - direct),
                    fx_unknown_owner_count=sum(item["owner"] == UNKNOWN_SYSTEM for item in items),
                    fx_candidate_fp=nesma["weighted_total"])
    validate_feature_values(features)
    return {column: features[column] for column in FEATURE_COLUMNS}


def retrieval_query(part):
    first_blocks = " ".join(block["text"] for block in part["blocks"][:6])
    return f"{part['title']}\n{first_blocks}"[:650]


def retrieve_sections(parts, index):
    """Return every prepared section with its optional knowledge hits."""
    for part in parts:
        hits = index.search(retrieval_query(part)) if index is not None and part["loan"] else []
        yield part, hits


def retrieval_log(sections):
    return [
        {
            "section": seq, "title": part["title"], "loan_scope": part["loan"],
            "block_ids": [block["block_id"] for block in part["blocks"]],
            "chunks": [{k: hit[k] for k in ("chunk_id", "source_id", "refs", "score")} for hit in hits],
        }
        for seq, (part, hits) in enumerate(sections, 1)
    ]


def _consensus(runs, planned_count):
    """Require a strict majority of all planned runs, even if one failed validation."""
    counts = Counter()
    by_key = {}
    for run in runs:
        for item in run:
            key = item_key(item)
            counts[key] += 1
            by_key.setdefault(key, []).append(item)
    items = []
    for key, support in counts.items():
        if support <= planned_count // 2:
            continue
        matching = by_key[key]
        fp, votes = Counter(i["fp"] for i in matching).most_common(1)[0]
        items.append({**matching[0], "fp": fp if votes > planned_count // 2 else None,
                      "votes": support})
    return items


def _stability(runs):
    if not runs:
        return {"valid_runs": 0, "feature_variation": {}, "mean_item_jaccard": None}
    features = [feature_values(v) for v in runs]
    values = {name: {"mean": mean(col), "std": pstdev(col), "min": min(col), "max": max(col)}
              for name, col in ((name, [f[name] for f in features]) for name in features[0])}
    sets = [{item_key(item) for item in run} for run in runs]
    jaccard = [len(a & b) / len(a | b) if a or b else 1 for a, b in combinations(sets, 2)]
    return {"valid_runs": len(runs), "feature_variation": values,
            "mean_item_jaccard": mean(jaccard) if jaccard else None}


def extract(path, request_id, models, *, mode="prior", index=None, temperature=0.0, seeds=(42,)):
    if mode not in ("plain", "prior", "rag") or (mode == "rag" and index is None):
        raise ValueError("RAG 模式需要先配置个贷知识库。")
    if not seeds or len(set(seeds)) != len(seeds) or (temperature == 0 and len(seeds) != 1):
        raise ValueError("种子必须唯一。贪心提取只运行一次。")
    parts, issues, audit, fingerprint = prepare(path)
    system = (ROOT / "prompts/extract_evidence.txt").read_text(encoding="utf-8")
    prior = (ROOT / "prompts/personal_lending_prior.txt").read_text(encoding="utf-8")
    inputs = list(retrieve_sections(parts, index if mode == "rag" else None))
    completed, log = [], []
    for seed in seeds:
        items, errors = [], []
        for seq, (part, hits) in enumerate(inputs, 1):
            blocks = part["blocks"]
            user = json.dumps({"章节": part["title"],
                               "需求正文": [{"block_id": b["block_id"], "text": b["text"]} for b in blocks],
                               "个贷知识": [{k: hit[k] for k in ("chunk_id", "topic", "text")} for hit in hits]},
                              ensure_ascii=False)
            instruction = system + ("\n" + prior if mode in ("prior", "rag") and part["loan"] else "")
            for attempt in range(2):
                try:
                    raw = models.generate(instruction, user, seed=seed, temperature=temperature, max_new_tokens=2600)
                    items.extend(decode(raw, blocks))
                    break
                except ValueError as error:
                    if attempt == 1:
                        errors.append({"section": seq, "reason": str(error)})
                    reason = str(error)
                    guidance = reason if reason.startswith("工作项") else "严格核对 JSON、类型枚举与逐字证据。"
                    instruction += "\n上次结果无效。" + guidance
        log.append({"seed": seed, "invalid_sections": errors, "valid_items": len(items)})
        if not errors:
            completed.append(_merge(items))
    items = _consensus(completed, len(seeds))
    nesma = candidate_ledger(items) if len(completed) > len(seeds) // 2 else None
    checkpoint = models.weights / "Qwen3-30B-A3B"
    identity = [(p.name, digest(p.read_text(encoding="utf-8"))) for p in sorted(checkpoint.glob("*.json"))
                if p.name in ("config.json", "tokenizer_config.json", "model.safetensors.index.json")]
    profile = {"version": VERSION, "feature_schema": FEATURE_SCHEMA_VERSION,
               "mode": mode, "temperature": temperature, "seeds": list(seeds),
               "prompt": digest([system, prior]), "model": "Qwen3-30B-A3B-bf16",
               "model_files": dict(identity), "corpus": index.corpus_id if index is not None else None}
    return {"request_id": request_id, "complete": len(completed) == len(seeds),
            "extraction_quality": "pending", "content_fingerprint": fingerprint,
            "pipeline_fingerprint": pipeline_fingerprint(profile), "profile": profile,
            "issues": issues, "sanitization": audit, "items": items,
            "features": feature_values(items, nesma=nesma) if nesma is not None else {},
            "nesma": nesma, "runs": log, "stability": _stability(completed),
            "evidence_locators": {block["block_id"]: block["locator"]
                                  for part in parts for block in part["blocks"]
                                  if any(item["ref"] == block["block_id"] for item in items)},
            "retrieval": retrieval_log(inputs)}
