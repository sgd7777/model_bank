from __future__ import annotations

import json

from .common import ROOT, read_json
from .sanitization import has_label_text, PHONE


def validate_ir(ir: dict, doc: dict) -> None:
    try:
        from jsonschema import Draft202012Validator, ValidationError
    except ImportError as e:
        raise ValueError("缺少 jsonschema；请安装 requirements.txt。本机已检测到该包。") from e
    try:
        Draft202012Validator(read_json(ROOT / "schemas/requirement_v1.schema.json")).validate(ir)
    except ValidationError as e:
        raise ValueError("需求JSON不符合Schema：" + e.message) from e
    blocks = {b["block_id"]: b["text"] for b in doc["blocks"]}
    evidence = {}
    for e in ir["evidence"]:
        if e["id"] in evidence:
            raise ValueError("重复证据ID：" + e["id"])
        if e["block_id"] not in blocks or e["text"] not in blocks[e["block_id"]]:
            raise ValueError("证据必须是已解析块内的逐字片段：" + e["id"])
        if has_label_text(e["text"]):
            raise ValueError("证据中发现目标标签。")
        evidence[e["id"]] = e
    ids = set()
    def visit(value):
        if isinstance(value, dict):
            if "id" in value and value not in ir["evidence"]:
                if value["id"] in ids:
                    raise ValueError("重复业务项ID：" + value["id"])
                ids.add(value["id"])
            refs = value.get("evidence_ids", [])
            if any(ref not in evidence for ref in refs):
                raise ValueError("引用了不存在的证据。")
            if "state" in value:
                state = value["state"]
                if state in ("present", "absent", "conflict") and not refs:
                    raise ValueError("非未知事实缺少证据。")
                if state == "conflict" and len(refs) < 2:
                    raise ValueError("冲突需保留双方证据。")
                if state in ("unknown", "conflict") and "value" in value and value["value"] is not None:
                    raise ValueError("unknown 的值必须为 null。")
                if state in ("present", "absent") and "value" in value and value["value"] is None:
                    raise ValueError("明确事实不能把值填为 null。")
            for v in value.values():
                visit(v)
        elif isinstance(value, list):
            for v in value:
                visit(v)
    visit(ir)
    rule_ids = {r["id"] for r in ir["business_rules"]}
    for t in ir["tests_proposed"]:
        if not t["basis_rule_ids"] or not set(t["basis_rule_ids"]) <= rule_ids:
            raise ValueError("测试建议必须关联已有业务规则。")
    for key in ("state_change", "temporal_boundary", "historical_backfill", "new_permission", "reporting_implementation", "tests_explicit"):
        fact = ir["facts"][key]
        if (fact["state"] == "present" and fact["value"] is not True) or (fact["state"] == "absent" and fact["value"] is not False):
            raise ValueError("布尔事实的状态和值不一致：" + key)
    for p in ir["data_paths"]:
        if p["technical_interface_state"] == "unknown" and p["technical_interface_count"] is not None:
            raise ValueError("不能把未知物理接口数填写成业务路径数。")
    if ir["metadata"]["source_sha256"] != doc["source_sha256"]:
        raise ValueError("原文哈希不一致。")
    if ir["facts"]["tests_explicit"]["state"] != ir["tests_explicit"]["state"]:
        raise ValueError("明确测试要求状态不一致。")
    fact_texts = [ir["summary"]] + [x["description"] for group in ("changes", "business_rules", "tests_proposed") for x in ir[group]]
    if any(has_label_text(text) for text in fact_texts) or PHONE.search(json.dumps(ir, ensure_ascii=False)):
        raise ValueError("输出含目标标签或未脱敏联系方式。")
    for group in ("changes", "business_rules", "products", "data_paths", "exclusions"):
        serialized = [json.dumps({k:v for k,v in x.items() if k not in ("id", "evidence_ids")}, sort_keys=True, ensure_ascii=False) for x in ir[group]]
        if len(serialized) != len(set(serialized)):
            raise ValueError("存在重复业务项，需合并。")
    # This checks source integrity, not semantic entailment. Human extraction QA is still required.
