"""Remove target answers and dispatch sections before any extractor sees text."""
from __future__ import annotations

import copy
import re

LABEL = re.compile(r"工[时期]|工作量|人\s*[天日时]|person.?days?|man.?hours?|effort\s*[:：]|成本\s*[:：]", re.I)
HISTORY = re.compile(r"已派工|派工单|派工记录|历史工时|结项信息|实施结果|完成结果")
PERSON = re.compile(r"联\s*系\s*人|联\s*系\s*电\s*话|手机号码|邮箱|电子邮件|作\s*者|审\s*核")
PHONE = re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)|\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b")


def has_label_text(text: str) -> bool:
    return bool(LABEL.search(text) or HISTORY.search(text))


def sanitize_document(parsed: dict) -> tuple[dict, dict]:
    clean = copy.deepcopy(parsed)
    blocked_tables = set()
    for b in parsed["blocks"]:
        if b["kind"] == "table_cell" and (LABEL.search(b["text"]) or PERSON.search(b["text"])):
            blocked_tables.add(b["locator"]["table_id"])
    kept, removed, in_history = [], [], False
    for b in parsed["blocks"]:
        text = b["text"]
        if HISTORY.search(text):
            in_history = True
        reason = None
        if in_history:
            reason = "post_estimation_section"
        elif b["locator"].get("table_id") in blocked_tables:
            reason = "target_or_person_table"
        elif LABEL.search(text):
            reason = "target_answer"
        elif PERSON.search(text):
            reason = "personal_metadata"
        if reason:
            removed.append({"block_id": b["block_id"], "reason": reason})
            continue
        b["text"] = PHONE.sub("[已脱敏]", text)
        kept.append(b)
    clean["blocks"] = kept
    if not kept:
        raise ValueError("隔离标签后没有可用正文。")
    clean["issues"] = sorted(set(clean["issues"] + (["post_estimation_section_removed"] if in_history else [])))
    # Audit never includes target values. Historical labels are manually maintained separately.
    audit = {"removed_block_count": len(removed), "removed": removed,
             "policy_version": "sanitize-v1", "unstructured_person_names": "not_guaranteed_requires_desensitized_input"}
    return clean, audit
