from __future__ import annotations

import csv
from datetime import datetime, timezone
from pathlib import Path

from .common import read_jsonl, write_jsonl, write_json, ROOT
from .grading import band_for_hours
from .features import validate_features

ROLES = ("development", "testing")


def parse_time(text: str) -> datetime:
    if not text:
        raise ValueError("缺少估算时点/标签确认时间，不能声称完成时间回测。")
    value = datetime.fromisoformat(text.replace("Z", "+00:00"))
    if value.tzinfo is None:
        raise ValueError("时间必须含时区，例如 2026-06-11T10:00:00+08:00。")
    return value.astimezone(timezone.utc)


def load_manifest(path: Path, label_path: Path | None = None) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    required = {"requirement_id", "family_id", "system_id", "document_path", "estimation_as_of", "extraction_quality"}
    if not rows:
        raise ValueError("台账为空；模板只有表头，没有真实训练样本。")
    labels = {}
    if label_path is not None:
        with label_path.open(encoding="utf-8-sig", newline="") as handle:
            label_rows = list(csv.DictReader(handle))
        label_required = {"requirement_id", "label_kind", "scope_version", "label_quality", "label_confirmed_at",
                          "development_hours", "testing_hours"}
        for label in label_rows:
            if not label_required <= set(label) or label["requirement_id"] in labels:
                raise ValueError("标签字段缺失或需求ID重复；预计和实际标签请使用不同文件。")
            labels[label["requirement_id"]] = label
    seen = set()
    for row in rows:
        if not required <= set(row):
            raise ValueError("台账缺少字段：" + ",".join(sorted(required - set(row))))
        if not row["requirement_id"] or row["requirement_id"] in seen or not row["family_id"]:
            raise ValueError("需求ID必须唯一，family_id不能为空。")
        seen.add(row["requirement_id"])
        label = labels.get(row["requirement_id"], {})
        label_version = label.get("document_version")
        if label_version and label_version != row.get("document_version"):
            raise ValueError(f"需求 {row['requirement_id']} 的文档版本与工时标签版本不同。")
        for key in ("label_kind", "scope_version", "label_quality", "label_recorded_at", "label_confirmed_at", "label_source", "source_locator"):
            row[key] = label.get(key, "unknown" if key == "label_kind" else "")
        for role in ROLES:
            value = label.get(role + "_hours", "").strip()
            row[role + "_hours"] = float(value) if value else None
        document = Path(row["document_path"])
        row["document_path"] = str(document if document.is_absolute() else ROOT / document)
    return rows


def split_temporal(rows: list[dict], train_end: str, validation_end: str) -> dict[str, list[dict]]:
    train_cut, val_cut = parse_time(train_end), parse_time(validation_end)
    if train_cut >= val_cut:
        raise ValueError("训练截止时间必须早于验证截止时间。")
    if len({r["requirement_id"] for r in rows}) != len(rows):
        raise ValueError("需求ID重复。")
    # Union same family and exact normalized document duplicates, including transitive links.
    parent = list(range(len(rows)))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    def union(a, b):
        parent[find(a)] = find(b)
    families, contents = {}, {}
    preliminary = []
    for i, row in enumerate(rows):
        if not row.get("family_id") or not row.get("content_fingerprint"):
            raise ValueError("缺少家族编号或去标签文档指纹。")
        for mapping, key in ((families, row["family_id"]), (contents, row["content_fingerprint"])):
            if key in mapping:
                union(i, mapping[key])
            else:
                mapping[key] = i
        t = parse_time(row["estimation_as_of"])
        preliminary.append("train" if t <= train_cut else "validation" if t <= val_cut else "test")
    grouped = {}
    for i in range(len(rows)):
        grouped.setdefault(find(i), []).append(i)
    result = {s: [] for s in ("train", "validation", "test", "quarantine")}
    for indices in grouped.values():
        partitions = {preliminary[i] for i in indices}
        target = next(iter(partitions)) if len(partitions) == 1 else "quarantine"
        for i in indices:
            row = dict(rows[i])
            reason = "family_or_duplicate_crosses_time_boundary" if target == "quarantine" else None
            confirmed = row.get("label_confirmed_at")
            if target in ("train", "validation"):
                cut = train_cut if target == "train" else val_cut
                if not confirmed or parse_time(confirmed) > cut:
                    reason = "label_not_available_at_partition_cutoff"
            if reason:
                row["quarantine_reason"] = reason
                result["quarantine"].append(row)
            else:
                row["split"] = target
                result[target].append(row)
    return result


def check_disjoint(train: list[dict], validation: list[dict], test: list[dict] | None = None) -> None:
    partitions = [train, validation] + ([test] if test is not None else [])
    for key in ("requirement_id", "family_id", "content_fingerprint"):
        seen = set()
        for rows in partitions:
            values = {r[key] for r in rows}
            if seen & values:
                raise ValueError(f"数据泄漏：{key} 跨分区重复。")
            seen |= values


def validate_training_rows(train: list[dict], validation: list[dict], config: dict) -> str:
    check_disjoint(train, validation)
    if not train or not validation:
        raise ValueError("训练/验证集必须都非空。单份演示文档不足以训练。")
    if max(parse_time(r["estimation_as_of"]) for r in train) >= min(parse_time(r["estimation_as_of"]) for r in validation):
        raise ValueError("训练估算时点必须严格早于验证集。")
    cfg = config["training"]
    fingerprints = set()
    for expected, rows in (("train", train), ("validation", validation)):
        for row in rows:
            if row.get("split") != expected:
                raise ValueError("样本分区标识与文件不符，请先执行split。")
            validate_features(row["features"])
            if row.get("extraction_quality") != "verified":
                raise ValueError("提取结果尚未人工核验，不能训练正式分类器。")
            if row.get('source_kind') in ('public','public_original') and (
                    row.get('license_review_status') != 'verified' or not row.get('source_ref') or
                    row.get('source_verified') not in (True,'True','true')):
                raise ValueError('公开文档来源与训练使用许可尚未核验。')
            if row.get("label_quality") != "verified" or row.get("label_kind") != cfg["label_kind"] or row.get("scope_version") != cfg["scope_version"]:
                raise ValueError("只接受已核验、同一预计/实际口径与scope版本的标签。")
            if not row.get("label_confirmed_at"):
                raise ValueError("标签缺少确认时间。")
            fingerprints.add(row["pipeline_fingerprint"])
            for role in ROLES:
                band_for_hours(row[role + "_hours"], config)
    if len(fingerprints) != 1:
        raise ValueError("提取器/提示词/Schema/特征版本不一致，请统一重新生成。")
    # Respect the split cutoffs saved in split.json, and refuse edited future labels.
    train_cut = max(parse_time(r["label_confirmed_at"]) for r in train)
    if train_cut >= min(parse_time(r["estimation_as_of"]) for r in validation):
        raise ValueError("训练标签在验证需求估算后才可用，存在时间泄漏。")
    for rows in (train, validation):
        if len({r["content_fingerprint"] for r in rows}) != len(rows):
            raise ValueError("分区内存在完全重复内容，请先去重，不能靠复制文档扩充样本。")
    for role in ROLES:
        for rows, minimum, name in ((train, cfg["min_train_per_role"], "训练"), (validation, cfg["min_validation_per_role"], "验证")):
            valid = [r for r in rows if r[role + "_hours"] is not None]
            independent = len({r["family_id"] for r in valid})
            if independent < minimum:
                raise ValueError(f"{role} {name}独立家族有效标签不足：{independent} < {minimum}。不自动生成假数据。")
        classes = {band_for_hours(r[role + "_hours"], config) for r in train if r[role + "_hours"] is not None}
        if len(classes) < 2:
            raise ValueError(f"{role}训练标签只有一档，分类器没有可学习的类别差异。")
    return fingerprints.pop()
