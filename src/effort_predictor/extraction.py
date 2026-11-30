from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re

from .common import ROOT, SCHEMA_VERSION, EXTRACTOR_VERSION, digest, read_json


def provenance(config: dict, mode: str) -> dict:
    return {"extractor": mode, "extractor_version": EXTRACTOR_VERSION if mode == "rules" else "llm-local-v2",
            "model_revision": "none" if mode == "rules" else config["llm"]["revision_note"] + (";adapter=" + str(config["llm"].get("adapter_revision")) if config["llm"].get("adapter_path") else ""),
            "prompt_sha256": hashlib.sha256((ROOT / ("prompts/extract_v1.txt" if mode == "rules" else "prompts/extract_v2.txt")).read_bytes()).hexdigest(),
            "schema_sha256": hashlib.sha256((ROOT / "schemas/requirement_v1.schema.json").read_bytes()).hexdigest(),
            "systems_sha256": digest(config["systems"]), "knowledge_snapshot": "none"}


class RuleExtractor:
    """Deterministic, deliberately limited baseline for the supplied FTP example.

    Not an LLM; unsupported documents retain unknowns and no invented business items.
    """
    def extract(self, doc: dict, requirement_id: str, system_id: str, config: dict) -> dict:
        blocks = doc["blocks"]
        def find(*needles):
            return [b["block_id"] for b in blocks if all(n in b["text"] for n in needles)]
        used = set()
        def refs(ids):
            used.update(ids)
            return list(dict.fromkeys(ids))
        def item(id_, type_, description, ids, state="present"):
            return {"id": id_, "type": type_, "description": description,
                    "state": state, "evidence_ids": refs(ids)}
        def fact(value=None, state="unknown", ids=()):
            return {"value": value, "state": state, "evidence_ids": refs(ids)}
        facts = {name: fact() for name in (
            "system_lifecycle", "state_change", "temporal_boundary", "historical_backfill",
            "new_permission", "reporting_implementation", "technical_interface_count", "reuse_level", "tests_explicit")}
        changes, rules, products, paths, exclusions, conflicts, proposed = [], [], [], [], [], [], []
        unknowns = ["数据库变更与物理接口数量", "系统复用程度与技术实现", "跨系统团队责任和测试环境范围"]
        flags = ["rule_extractor_limited_coverage", "semantic_review_required"]
        ftp_profile = bool(find("FTP", "小微企业"))
        if system_id == "unknown":
            for key, aliases in config["systems"].items():
                if any(find(alias) for alias in aliases):
                    system_id = key
                    break
        if ftp_profile:
            # Product IDs are extracted from the actual product table, never from an answer fixture.
            for block in blocks:
                if block["kind"] != "table_cell" or not re.fullmatch(r"\d{6}", block["text"]):
                    continue
                loc = block["locator"]
                row = [b for b in blocks if b["kind"] == "table_cell"
                       and b["locator"]["table_id"] == loc["table_id"] and b["locator"]["row"] == loc["row"]]
                table = [b["text"] for b in blocks if b["kind"] == "table_cell" and b["locator"]["table_id"] == loc["table_id"]]
                if "产品编号" not in table:
                    continue
                name = next((b["text"] for b in row if b["locator"]["cell_index"] == loc["cell_index"] + 1), "未命名产品")
                if block["text"] not in {p["id"] for p in products}:
                    products.append({"id": block["text"], "name": name, "state": "present", "evidence_ids": refs([b["block_id"] for b in row])})
            rulespecs = [
                ("product_scope", "按产品范围表限定适用产品", [e for p in products for e in p["evidence_ids"]]),
                ("eligibility", "经济性质为小微企业的未结清借据", find("小微企业", "未结清借据")),
                ("attribute_source", "取借款人名下置顶客户信息的经济性质", find("置顶", "经济性质")),
                ("temporal_scope", "上线前已放款无需初始打标，仅对上线后新增放款打标", find("上线前", "上线后")),
                ("state_update", "经济性质变化后按最新值更新标识并推送", find("经济性质发生变化", "更新标识")),
                ("coexistence", "与其他FTP优惠标识并列且不互斥", find("并列", "不互斥"))]
            for i, (typ, desc, ids) in enumerate(rulespecs, 1):
                if ids:
                    rules.append(item(f"R{i}", typ, desc, ids))
            by_type = {r["type"]: r for r in rules}
            def add_change(id_, typ, operation, desc, ids):
                if ids:
                    changes.append({**item(id_, typ, desc, ids), "operation": operation})
            eligibility = by_type.get("eligibility", {}).get("evidence_ids", [])
            auto = list(dict.fromkeys(find("自动", "打标") + find("自动", "标记") + eligibility))
            add_change("C1", "business_rule", "add", "增加小微企业贷款FTP优惠标识判断逻辑", auto if eligibility else [])
            update = by_type.get("state_update", {}).get("evidence_ids", [])
            add_change("C2", "business_rule", "add", "经济性质变化后更新优惠标识", update)
            ui = find("借据详情", "新增")
            report = find("灵活日报", "查看")
            downstream = find("推送至数仓", "供FTP系统使用")
            add_change("C3", "ui", "modify", "借据详情增加优惠标识展示", ui)
            add_change("C4", "reporting", "unknown", "灵活日报支持查看，具体实现变更未知", report)
            add_change("C5", "data_exchange", "unknown", "标识推送数仓供FTP使用，通道变更方式未知", downstream)
            if downstream:
                paths.append({"id": "D1", "business_path": ["个人信贷系统", "数仓", "FTP系统"],
                              "state": "present", "technical_interface_count": None,
                              "technical_interface_state": "unknown", "evidence_ids": refs(downstream)})
            if update:
                facts["state_change"] = fact(True, "present", update)
            temporal = by_type.get("temporal_scope", {}).get("evidence_ids", [])
            if temporal:
                facts["temporal_boundary"] = fact(True, "present", temporal)
                facts["historical_backfill"] = fact(False, "absent", temporal)
                exclusions.append(item("X1", "historical_backfill", "上线前已放款借据不做初始打标", temporal, "absent"))
            permissions = find("权限沿用", "现有权限")
            if permissions:
                facts["new_permission"] = fact(False, "absent", permissions)
                exclusions.append(item("X2", "new_permission", "沿用系统现有权限", permissions, "absent"))
            # Locate the following paragraph rather than treating every template 不涉及 as a global fact.
            io_none = []
            for i, block in enumerate(blocks[:-1]):
                if re.match(r"^3\.2\.1\.5\s+输入输出要素$", block["text"]):
                    if blocks[i + 1]["text"] == "不涉及":
                        io_none = [block["block_id"], blocks[i + 1]["block_id"]]
            if downstream and io_none:
                conflicts.append(item("CF1", "input_output_scope", "正文要求下送数据，但模板输入输出要素写不涉及，需确认其含义", downstream + io_none, "conflict"))
            unknowns += ["更新标识的触发方式、频率与反向清除规则", "属性变化更新覆盖的借据范围",
                         "灵活日报是否需修改既有实现", "数仓链路复用程度及是否另有直连FTP通路"]
            suggestions = [
                ("范围内外产品、小微与非小微、未结清与已结清借据的打标组合", ["R1", "R2"]),
                ("上线前后放款边界与置顶客户信息取值", ["R3", "R4"]),
                ("经济性质双向变化后的标识及下游一致性；反向清除规则待确认", ["R5"]),
                ("多个FTP优惠标识并存", ["R6"])]
            rule_ids = {r["id"] for r in rules}
            for i, (desc, bases) in enumerate(suggestions, 1):
                if all(b in rule_ids for b in bases):
                    proposed.append({"id": f"T{i}", "description": desc, "basis_rule_ids": bases, "provenance": "inferred"})
        else:
            flags.append("unsupported_document_for_rule_profile")
            unknowns.append("规则提取器未覆盖该业务；需要本地LLM或人工审定JSON")
        all_text = "\n".join(b["text"] for b in blocks)
        if "界面截图" in all_text and "已移除" in all_text:
            flags.append("redacted_figure_unavailable")
            unknowns.append("原界面截图已移除，视觉细节未覆盖")
        if "5.1" in all_text and not re.search(r"第\s*5\s*章", all_text):
            flags.append("implementation_sections_missing")
            unknowns.append("目录列出的实施条件、时间要求与原型正文未提供")
        if conflicts:
            flags.append("document_conflict")
        if doc["images"]:
            unknowns.append("内嵌图片尚未进行OCR，不能声称已读取图片内容")
        evidence = [{"id": b["block_id"], "block_id": b["block_id"], "text": b["text"]} for b in blocks if b["block_id"] in used]
        summary = "；".join(c["description"] for c in changes)
        return {"schema_version": SCHEMA_VERSION, "metadata": {"requirement_id": requirement_id, "source_sha256": doc["source_sha256"]},
                "primary_system_id": system_id, "summary": summary, "changes": changes, "business_rules": rules,
                "products": products, "data_paths": paths, "facts": facts,
                "tests_explicit": {"state": "unknown", "items": [], "evidence_ids": []},
                "tests_proposed": proposed, "exclusions": exclusions, "unknowns": list(dict.fromkeys(unknowns)),
                "conflicts": conflicts, "review_flags": sorted(set(flags + doc["issues"])), "evidence": evidence,
                "provenance": provenance(config, "rules")}


class LocalQwenExtractor:
    """Backward-compatible name for the local Transformers backend."""
    def extract(self, doc, requirement_id, system_id, config):
        from .local_llm import TransformersLocalExtractor
        return TransformersLocalExtractor().extract(doc, requirement_id, system_id, config)
