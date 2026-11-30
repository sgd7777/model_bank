"""Generation quality evaluation, separate from effort classification accuracy."""
from __future__ import annotations

from collections import Counter
import json
import re
from pathlib import Path

from .common import read_jsonl, write_json, write_jsonl
from .local_llm import OWNED, assemble_ir, parse_json_object
from .llm_training import human_provenance, validate_record
from .validation import validate_ir


def safe_ratio(numerator: int, denominator: int):
    return numerator / denominator if denominator else None


def set_scores(actual: set, expected: set) -> dict:
    matched = len(actual & expected)
    precision = safe_ratio(matched, len(actual))
    recall = safe_ratio(matched, len(expected))
    f1 = (2 * matched / (len(actual) + len(expected))) if actual or expected else None
    return {"predicted": len(actual), "gold": len(expected), "matched": matched,
            "precision": precision, "recall": recall, "f1": f1}


def evidence_references(value) -> list[str]:
    result = []
    if isinstance(value, dict):
        result.extend(value.get("evidence_ids", []))
        for item in value.values(): result.extend(evidence_references(item))
    elif isinstance(value, list):
        for item in value: result.extend(evidence_references(item))
    return result


def item_keys(ir: dict, group: str) -> set:
    # Description paraphrases and arbitrary generated item IDs must not dominate this proxy metric.
    return {(item.get("type"), item.get("operation") if group == "changes" else None,
             item.get("state"), tuple(sorted(set(item.get("evidence_ids", []))))) for item in ir[group]}


def evaluate_saved_predictions(records: list[dict], predictions: list[dict], extraction_config: dict,
                               partition: str = "test") -> dict:
    if not records:
        raise ValueError("抽取评测集为空；不能用单案例或空结果声称泛化质量。")
    if partition not in ("validation", "test"):
        raise ValueError("抽取评测只接收validation或test，不能把训练拟合当留出指标。")
    by_id = {}
    for prediction in predictions:
        id_ = prediction.get("requirement_id")
        if not id_ or id_ in by_id:
            raise ValueError("预测文件需求ID缺失或重复。")
        by_id[id_] = prediction
    expected_ids = {record["requirement_id"] for record in records}
    if set(by_id) - expected_ids:
        raise ValueError("预测文件包含不属于当前评价集的ID。")
    details = []
    totals = Counter()
    rule_predicted, rule_expected, rule_matched = 0, 0, 0
    change_predicted, change_expected, change_matched = 0, 0, 0
    unknown_predicted, unknown_expected, unknown_matched = 0, 0, 0
    for row in records:
        validate_record(row, partition, extraction_config)
        id_ = row["requirement_id"]
        gold = json.loads(row["completion"])
        prediction = by_id.get(id_, {})
        entry = {"requirement_id": id_, "json_valid": False, "contract_valid": False}
        expected_rules = item_keys(gold, "business_rules")
        expected_changes = item_keys(gold, "changes")
        rule_expected += len(expected_rules)
        change_expected += len(expected_changes)
        expected_unknowns = {name for name, fact in gold["facts"].items() if fact["state"] in ("unknown", "conflict")}
        unknown_expected += len(expected_unknowns)
        pred = None
        try:
            if "error" in prediction:
                raise ValueError(str(prediction["error"]))
            raw = prediction.get("prediction")
            if isinstance(raw, str):
                pred = parse_json_object(raw)
            elif isinstance(raw, dict):
                pred = raw
            else:
                raise ValueError("缺少有效模型预测。")
            entry["json_valid"] = True
            totals["json_valid"] += 1
            refs = evidence_references(pred)
            available = {block["block_id"] for block in row["document"]["blocks"]}
            totals["evidence_references"] += len(refs)
            totals["existing_evidence_references"] += sum(ref in available for ref in refs)
            if "metadata" in pred:
                if pred["metadata"].get("requirement_id") != id_:
                    raise ValueError("预测metadata中的需求ID不匹配。")
                validate_ir(pred, row["document"])
                business = {key: value for key, value in pred.items() if key not in OWNED}
            else:
                assemble_ir(pred, row["document"], id_, row["primary_system_id"], human_provenance(extraction_config))
                business = pred
            entry["contract_valid"] = True
            totals["contract_valid"] += 1
            actual_rules = item_keys(business, "business_rules")
            actual_changes = item_keys(business, "changes")
            rscore, cscore = set_scores(actual_rules, expected_rules), set_scores(actual_changes, expected_changes)
            rule_predicted += len(actual_rules)
            rule_matched += rscore["matched"]
            change_predicted += len(actual_changes)
            change_matched += cscore["matched"]
            entry["rule_type_evidence_proxy"] = rscore
            entry["change_type_evidence_proxy"] = cscore
            for name, fact in gold["facts"].items():
                actual_fact = business["facts"][name]
                totals["fact_fields"] += 1
                totals["fact_state_correct"] += actual_fact["state"] == fact["state"]
                totals["fact_value_and_state_correct"] += (actual_fact["state"], actual_fact["value"]) == (fact["state"], fact["value"])
            actual_unknowns = {name for name, fact in business["facts"].items() if fact["state"] in ("unknown", "conflict")}
            unknown_predicted += len(actual_unknowns)
            unknown_matched += len(actual_unknowns & expected_unknowns)
            totals["explicit_test_state_correct"] += business["tests_explicit"]["state"] == gold["tests_explicit"]["state"]
        except (ValueError, KeyError, TypeError) as error:
            entry["error"] = str(error)
            # Failed samples remain in whole-corpus recall denominators.
            totals["failed_fact_fields"] += len(gold["facts"])
        details.append(entry)
    def micro(predicted, expected, matched):
        return {"predicted": predicted, "gold": expected, "matched": matched,
                "precision": safe_ratio(matched, predicted), "recall": safe_ratio(matched, expected),
                "f1": 2 * matched / (predicted + expected) if predicted + expected else None}
    total_facts = totals["fact_fields"] + totals["failed_fact_fields"]
    return {"partition": partition, "sample_count": len(records), "json_valid_rate": totals["json_valid"] / len(records),
            "contract_valid_rate": totals["contract_valid"] / len(records),
            "existing_evidence_id_rate": safe_ratio(totals["existing_evidence_references"], totals["evidence_references"]),
            "rules_type_evidence_micro": micro(rule_predicted, rule_expected, rule_matched),
            "changes_type_evidence_micro": micro(change_predicted, change_expected, change_matched),
            "fact_state_accuracy_all_samples": safe_ratio(totals["fact_state_correct"], total_facts),
            "fact_value_and_state_accuracy_all_samples": safe_ratio(totals["fact_value_and_state_correct"], total_facts),
            "unknown_or_conflict_detection": micro(unknown_predicted, unknown_expected, unknown_matched),
            "explicit_test_state_accuracy_all_samples": totals["explicit_test_state_correct"] / len(records),
            "details": details,
            "limitations": ["规则/变更集合按类型、状态与证据ID匹配，是代理指标，不是语义准确率。",
                            "有效证据ID只能证明位置存在，不能证明原文蕴含事实，仍需人工审核。",
                            "该报告不评价开发/测试工时分类器，也不从JSON通过率推断业务准确率。"]}


def generate_predictions(records: list[dict], extraction_config: dict, extractor_name: str) -> list[dict]:
    if extractor_name == "rules":
        from .extraction import RuleExtractor
        extractor = RuleExtractor()
    elif extractor_name == "qwen-local":
        from .extraction import LocalQwenExtractor
        extractor = LocalQwenExtractor()
    elif extractor_name == "openai-local":
        from .local_llm import OpenAICompatibleExtractor
        extractor = OpenAICompatibleExtractor()
    else:
        raise ValueError("未知抽取后端。")
    predictions = []
    for row in records:
        item = {"requirement_id": row["requirement_id"]}
        try:
            item["prediction"] = extractor.extract(row["document"], row["requirement_id"], row["primary_system_id"], extraction_config)
        except (ValueError, OSError, RuntimeError) as error:
            item["error"] = str(error)
        predictions.append(item)
    return predictions
