"""Two independent decision trees, trained only on reviewed person-day labels.

The extractor never receives the label file. After training, export plain JSON
splits and leaf labels for offline prediction without executable model artifacts.
"""
from __future__ import annotations

import csv
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np

from .classification_metrics import classification_metrics
from .common import digest, load_config, read_json, read_jsonl, write_json
from .grading import band_range
from .research_pipeline import FEATURE_SCHEMA_VERSION, validate_feature_values

ROLES = ("development", "testing")
MODEL_VERSION = "day-trees-v1"
BLOCKED_NAME = re.compile(r"_(days?|hours?|persondays?|manhours?|labels?|targets?|bands?|"
                          r"effort|estimates?|estimated|ids?|fingerprint|hash|split|seed)(_|$)")


def band_for_days(days, config: dict) -> str | None:
    """Assign directly to the configured closed upper boundaries, without rounding."""
    if days is None or (isinstance(days, str) and not days.strip()):
        return None
    if isinstance(days, bool):
        raise ValueError("标签必须是非负有限人天数。")
    value = float(days)
    if not math.isfinite(value) or value < 0:
        raise ValueError("标签必须是非负有限人天数。")
    for band in config["bands"]:
        if band["upper_days"] is None or value <= band["upper_days"]:
            return band["name"]
    raise ValueError("分档配置缺少无上界档位。")


def _index(rows: list[dict]) -> dict[str, dict]:
    indexed = {}
    for row in rows:
        key = row.get("request_id", row.get("requirement_id"))
        if not isinstance(key, str) or not key.strip() or key != key.strip() or key in indexed:
            raise ValueError("需求 ID 为空、格式错误或重复。每份需求只能提交一行聚合特征。")
        if row.get("requirement_id", key) != key:
            raise ValueError("需求 ID 别名不一致。")
        indexed[key] = row
    if not indexed:
        raise ValueError("没有可用的需求记录。")
    return indexed


def _labels(source) -> dict[str, dict]:
    if isinstance(source, (str, Path)):
        path = Path(source)
        if path.suffix.lower() == ".csv":
            with path.open(encoding="utf-8-sig", newline="") as handle:
                source = list(csv.DictReader(handle))
        else:
            source = read_jsonl(path)
    return _index(source)


def _matrix(rows: list[dict], names: list[str], fingerprint: str | None) -> np.ndarray:
    if not names or any(not re.fullmatch(r"fx_[a-z][a-z0-9_]*", k) or BLOCKED_NAME.search(k) for k in names):
        raise ValueError("只允许 fx_ 前缀的业务特征，禁止输入标签、工期、标识或分区。")
    values = []
    for row in rows:
        if row.get("pipeline_fingerprint") != fingerprint:
            raise ValueError("特征流水线版本不一致。")
        features = row["features"]
        schema = (row.get("profile") or {}).get("feature_schema")
        if schema is not None:
            if schema != FEATURE_SCHEMA_VERSION:
                raise ValueError("不支持该特征契约版本。")
            validate_feature_values(features)
        if set(features) != set(names):
            raise ValueError("特征列不一致。")
        vector = [features[k] for k in names]
        if any(type(v) not in (float, int) or not math.isfinite(v) or abs(v) > np.finfo(np.float32).max
               for v in vector):
            raise ValueError("特征必须是有限数值。未知值请在提取层显式标记。")
        values.append(vector)
    # Match sklearn's internal precision at split thresholds during standalone inference.
    return np.asarray(values, dtype=np.float32)


def _partitions(rows, labels, policy, active, seen=None):
    data, targets = _index(rows), _labels(labels)
    if data.keys() != targets.keys():
        raise ValueError("特征和标签的需求 ID 不完全对应。")
    parts = {name: [] for name in active}
    family_split, documents = {}, set()
    used = {"request_id": set(), "family_id": set(), "content_fingerprint": set()}
    for key, row in data.items():
        label = targets[key]
        split, family = label.get("split"), label.get("family_id")
        if split not in ("train", "validation", "test"):
            raise ValueError("请为每个家族指定 train、validation 或 test 分区。")
        if not isinstance(family, str) or not family.strip() or family != family.strip():
            raise ValueError("缺少有效 family_id。")
        if family_split.setdefault(family, split) != split:
            raise ValueError("同一需求家族跨分区，存在数据泄漏。")
        fingerprint = row.get("content_fingerprint", label.get("content_fingerprint"))
        if not isinstance(fingerprint, str) or not re.fullmatch("[0-9a-f]{64}", fingerprint):
            raise ValueError("缺少规范化正文的 SHA256 指纹。")
        if label.get("content_fingerprint", fingerprint) != fingerprint or fingerprint in documents:
            raise ValueError("文档指纹重复或与标签记录不符。")
        documents.add(fingerprint)
        if split not in active:
            continue  # Do not inspect holdout outcomes during development.
        if label.get("label_quality") != "verified" or any(
            label.get(k) != policy[k] for k in ("label_kind", "scope_version")
        ):
            raise ValueError("仅使用复核通过、标签类型与范围版本一致的人天标签。")
        if row.get("extraction_quality") != "verified" or row.get("complete") is False:
            raise ValueError("请先复核特征。")
        record = {role: band_for_days(label.get(role + "_days"), policy) for role in ROLES}
        if not any(record.values()):
            raise ValueError("每份纳入分类的需求至少需要一个已核验人天标签。")
        for field, val in (("request_id", key), ("family_id", family), ("content_fingerprint", fingerprint)):
            used[field].add(digest(val))
        parts[split].append((family, row, record))
    if seen and any(ids.intersection(seen[k]) for k, ids in used.items()):
        raise ValueError("测试集与训练或验证集的需求、家族或正文重叠。")
    if not all(parts.values()):
        raise ValueError("指定分区不能为空。")
    return parts, {k: sorted(ids) for k, ids in used.items()}


def _export(tree, names) -> list[dict]:
    nodes = tree.tree_
    result = []
    for i, left in enumerate(nodes.children_left):
        if left == -1:
            result.append({"band": names[tree.classes_[nodes.value[i, 0].argmax()]]})
        else:
            result.append({"column": int(nodes.feature[i]), "threshold": float(nodes.threshold[i]),
                           "left": int(left), "right": int(nodes.children_right[i])})
    return result


def _predict(tree, vector) -> str:
    index = 0
    for _ in tree:
        node = tree[index]
        if "band" in node:
            return node["band"]
        left = float(vector[node["column"]]) <= node["threshold"]
        index = node["left" if left else "right"]
    raise ValueError("决策树节点存在循环。")


def _inputs(model, rows):
    return _matrix(rows, model["feature_names"], model["pipeline_fingerprint"])


def _score(model, partition, split):
    names = [b["name"] for b in model["bands"]]
    matrix = _inputs(model, [row for _, row, _ in partition])
    report = {"partition": split, "roles": {}}
    for role in ROLES:
        truth, predictions = [], []
        for vector, (_, _, labels) in zip(matrix, partition):
            if labels[role] is not None:
                truth.append(labels[role])
                predictions.append(_predict(model["trees"][role], vector))
        report["roles"][role] = classification_metrics(truth, predictions, names)
    return report


def train_trees(rows: list[dict], labels: list[dict] | Path, out_dir: Path, *, config=None) -> dict:
    """Fit on train and report validation only. The test split is deliberately separate."""
    from sklearn import __version__ as sklearn_version
    from sklearn.tree import DecisionTreeClassifier

    config = config or load_config()
    cfg = config["training"]
    policy = {"bands": config["bands"], "label_kind": cfg["label_kind"], "scope_version": cfg["scope_version"]}
    parts, seen = _partitions(rows, labels, policy, ("train", "validation"))
    first = parts["train"][0][1]
    names = [b["name"] for b in config["bands"]]
    params = {"random_state": cfg["random_seed"], "max_depth": 5, "min_samples_leaf": 2}
    model = {**policy, "version": MODEL_VERSION, "sklearn": sklearn_version,
             "feature_names": sorted(first["features"]), "pipeline_fingerprint": first.get("pipeline_fingerprint"),
             "parameters": params, "seen": seen, "trees": {}, "training_distribution": {}}
    for role in ROLES:
        valid = {}
        for split, partition in parts.items():
            valid[split] = [entry for entry in partition if entry[2][role] is not None]
            groups = len({family for family, _, _ in valid[split]})
            minimum = cfg[f"min_{split}_per_role"]
            if groups < minimum:
                raise ValueError(f"{role} 在 {split} 的独立家族有效标签不足，已有 {groups}，需要 {minimum}。")
        x = _inputs(model, [row for _, row, _ in valid["train"]])
        y = [record[role] for _, _, record in valid["train"]]
        if len(set(y)) < 2:
            raise ValueError(f"{role} 的训练标签至少需要两档。")
        tree = DecisionTreeClassifier(**params).fit(x, [names.index(name) for name in y])
        exported = _export(tree, names)
        if [_predict(exported, v) for v in x] != [names[i] for i in tree.predict(x)]:
            raise RuntimeError("离线树与 sklearn 的训练集预测不一致。")
        model["trees"][role] = exported
        model["training_distribution"][role] = dict(Counter(y))

    report = _score(model, parts["validation"], "validation")
    if out_dir.exists() and any(out_dir.iterdir()):
        raise ValueError("请为训练产物指定新的目录。")
    write_json(out_dir / "day_trees.json", model)
    write_json(out_dir / "validation_metrics.json", report)
    return report


def _load(model_dir: Path):
    model = read_json(model_dir / "day_trees.json")
    if model.get("version") != MODEL_VERSION:
        raise ValueError("模型版本不匹配。")
    return model


def predict_trees(rows: list[dict], model_dir: Path) -> list[dict]:
    if any(row.get("complete") is False for row in rows):
        raise ValueError("请先修复未完成的抽取结果。")
    model = _load(model_dir)
    indexed = _index(rows)
    results = []
    for key, vector in zip(indexed, _inputs(model, rows)):
        prediction = {"request_id": key}
        for role in ROLES:
            name = _predict(model["trees"][role], vector)
            prediction[role] = {"band": name, "range": band_range(name, model)}
        results.append(prediction)
    return results


def evaluate_trees(rows: list[dict], labels: list[dict] | Path, model_dir: Path) -> dict:
    """Call only after freezing model choices. Test may be supplied alone or with other splits."""
    model = _load(model_dir)
    parts, _ = _partitions(rows, labels, model, ("test",), model["seen"])
    return _score(model, parts["test"], "test")
