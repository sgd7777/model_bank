"""Convert reviewed actual worklogs to the project's separate development/QA labels."""
from __future__ import annotations

import argparse
import csv
from decimal import Decimal
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from effort_predictor.common import write_json
from effort_predictor.dataset import ROLES, parse_time


SCOPE_FIELDS = (
    "requirement_id", "document_version", "scope_version", "development_status",
    "testing_status", "scope_source", "scope_confirmed_at", "reviewer_id",
)
WORKLOG_FIELDS = (
    "worklog_id", "requirement_id", "document_version", "scope_version", "activity_code",
    "effort_seconds", "started_at", "recorded_at", "evidence_ref",
)
LABEL_FIELDS = (
    "requirement_id", "label_kind", "scope_version", "label_quality", "development_hours",
    "testing_hours", "label_recorded_at", "label_confirmed_at", "label_source", "source_locator",
    "document_version",
)
ROLE_STATUSES = {"complete", "confirmed_zero", "unknown"}
ACTIVITY_ROLE = {
    "DEV_DESIGN": "development",
    "DEV_IMPLEMENTATION": "development",
    "DEV_REVIEW": "development",
    "DEV_UNIT_TEST": "development",
    "DEV_INTEGRATION": "development",
    "DEV_DEFECT_FIX": "development",
    "QA_PLAN": "testing",
    "QA_TEST_DESIGN": "testing",
    "QA_TEST_EXECUTION": "testing",
    "QA_INTEGRATION": "testing",
    "QA_REGRESSION": "testing",
    "QA_RETEST": "testing",
    "QA_AUTOMATION": "testing",
}


def read_rows(path: Path, fields: tuple[str, ...]) -> list[tuple[int, dict[str, str]]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        headers = reader.fieldnames or []
        missing = set(fields) - set(headers)
        if missing or len(set(headers)) != len(headers):
            raise ValueError(f"{path.name} CSV 表头缺失或重复。缺失：{', '.join(sorted(missing))}")
        rows = []
        for row in reader:
            line = reader.line_num
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"{path.name} 第 {line} 行的列数与 CSV 表头不一致。")
            rows.append((line, {name: value.strip() for name, value in row.items()}))
        return rows


def require_fields(row: dict[str, str], fields: tuple[str, ...], location: str) -> None:
    missing = [name for name in fields if not row.get(name)]
    if missing:
        raise ValueError(f"{location} 缺少必填字段：{', '.join(missing)}")


def aggregate_worklogs(scope_path: Path, worklogs_path: Path, mark_verified: bool = False):
    scopes = {}
    for line, row in read_rows(scope_path, SCOPE_FIELDS):
        location = f"{scope_path.name} 第 {line} 行"
        required = SCOPE_FIELDS[:-1]
        if mark_verified:
            required = SCOPE_FIELDS
        require_fields(row, required, location)
        requirement_id = row["requirement_id"]
        if requirement_id in scopes:
            raise ValueError(f"{location} 需求 ID 重复：{requirement_id}。标签表每个需求 ID 只允许关联一个文档版本。")
        for role in ROLES:
            status = row[f"{role}_status"]
            if status not in ROLE_STATUSES:
                raise ValueError(f"{location} {role}_status 无效：{status}。须选 complete、confirmed_zero 或 unknown。")
        try:
            confirmed_at = parse_time(row["scope_confirmed_at"])
        except ValueError as error:
            raise ValueError(f"{location} scope_confirmed_at 无效：{error}") from error
        scopes[requirement_id] = {"row": row, "confirmed_at": confirmed_at, "logs": []}
    if not scopes:
        raise ValueError("范围台账为空。请先逐需求登记版本、统计口径、角色完成状态和证据。")
    if len({scope["row"]["scope_version"] for scope in scopes.values()}) != 1:
        raise ValueError("一个标签 CSV 仅可包含同一 scope_version。请按统计口径分别导出。")

    seen = {}
    exact_duplicates = 0
    for line, row in read_rows(worklogs_path, WORKLOG_FIELDS):
        location = f"{worklogs_path.name} 第 {line} 行"
        require_fields(row, WORKLOG_FIELDS, location)
        worklog_id = row["worklog_id"]
        if worklog_id in seen:
            if seen[worklog_id] != row:
                raise ValueError(f"{location} 同一个 worklog_id 有冲突记录：{worklog_id}。请核对源系统导出。")
            exact_duplicates += 1
            continue
        seen[worklog_id] = row
        scope = scopes.get(row["requirement_id"])
        if scope is None:
            raise ValueError(f"{location} 工时记录的需求 ID 不在范围台账：{row['requirement_id']}")
        for field in ("document_version", "scope_version"):
            if row[field] != scope["row"][field]:
                raise ValueError(f"{location} {field} 与范围台账不一致：{worklog_id}")
        seconds_text = row["effort_seconds"]
        if not re.fullmatch(r"[0-9]+", seconds_text) or int(seconds_text) <= 0:
            raise ValueError(f"{location} effort_seconds 必须为正整数人秒。确认零投入请填角色状态 confirmed_zero。")
        try:
            started_at = parse_time(row["started_at"])
            recorded_at = parse_time(row["recorded_at"])
        except ValueError as error:
            raise ValueError(f"{location} 工时记录时间无效：{error}") from error
        if recorded_at < started_at:
            raise ValueError(f"{location} 工时记录时点早于活动开始时点：{worklog_id}")
        scope["logs"].append({
            "worklog_id": worklog_id,
            "activity_code": row["activity_code"],
            "seconds": int(seconds_text),
            "recorded_at": recorded_at,
            "evidence_ref": row["evidence_ref"],
        })

    labels, audit_rows = [], []
    for requirement_id, scope in scopes.items():
        row = scope["row"]
        confirmed_at = scope["confirmed_at"]
        logs = scope["logs"]
        issues = []
        totals = {role: 0 for role in ROLES}
        latest_log = max((log["recorded_at"] for log in logs), default=None)
        for log in logs:
            role = ACTIVITY_ROLE.get(log["activity_code"])
            if role is None:
                issues.append({"reason": "activity_needs_adjudication", "worklog_id": log["worklog_id"],
                               "activity_code": log["activity_code"]})
            else:
                totals[role] += log["seconds"]
        unclear_activity = bool(issues)
        if latest_log is not None and latest_log > confirmed_at:
            issues.append({"reason": "scope_review_before_last_worklog"})
        hours = {}
        for role in ROLES:
            status = row[f"{role}_status"]
            hours[role] = ""
            if status == "complete" and totals[role] == 0:
                issues.append({"reason": "complete_without_positive_worklog", "role": role})
            elif status == "confirmed_zero" and totals[role] > 0:
                issues.append({"reason": "confirmed_zero_conflicts_with_worklog", "role": role})
            elif not unclear_activity and status in {"complete", "confirmed_zero"}:
                hours[role] = str(Decimal(totals[role]) / Decimal(3600))
        verified = mark_verified and not issues and any(hours.values())
        source_locator = json.dumps({
            "scope_source": row["scope_source"],
            "scope_confirmed_at": confirmed_at.isoformat(),
            "reviewer_id": row["reviewer_id"] or None,
            "worklogs": [{"id": log["worklog_id"], "evidence": log["evidence_ref"]} for log in logs],
        }, ensure_ascii=False, separators=(",", ":"))
        labels.append({
            "requirement_id": requirement_id,
            "document_version": row["document_version"],
            "label_kind": "actual",
            "scope_version": row["scope_version"],
            "label_quality": "verified" if verified else "pending",
            "development_hours": hours["development"],
            "testing_hours": hours["testing"],
            "label_recorded_at": (latest_log or confirmed_at).isoformat(),
            "label_confirmed_at": confirmed_at.isoformat() if verified else "",
            "label_source": "actual_worklog_aggregation",
            "source_locator": source_locator,
        })
        audit_rows.append({
            "requirement_id": requirement_id,
            "document_version": row["document_version"],
            "role_status": {role: row[f"{role}_status"] for role in ROLES},
            "observed_seconds_by_role": totals,
            "issues": issues,
        })
    report = {
        "source_kind": "actual_worklog_aggregation",
        "scope_version": next(iter(scopes.values()))["row"]["scope_version"],
        "unit_input": "person_seconds",
        "unit_output": "person_hours",
        "requirements": len(labels),
        "unique_worklogs": len(seen),
        "exact_duplicates_ignored": exact_duplicates,
        "human_review_asserted": mark_verified,
        "verified_requirements": sum(label["label_quality"] == "verified" for label in labels),
        "verified_both_roles": sum(
            label["label_quality"] == "verified" and bool(label["development_hours"]) and bool(label["testing_hours"])
            for label in labels
        ),
        "requirements_requiring_adjudication": sum(bool(row["issues"]) for row in audit_rows),
        "rows": audit_rows,
    }
    return labels, report


def main() -> int:
    parser = argparse.ArgumentParser(description="按需求和文档版本汇总真实开发、测试人时，默认保留待审核状态。")
    parser.add_argument("--scope", type=Path, required=True, help="基于 data/labels/worklog_scope_template.csv")
    parser.add_argument("--worklogs", type=Path, required=True, help="基于 data/labels/worklogs_template.csv")
    parser.add_argument("--output", type=Path, required=True, help="实际工时标签 CSV，兼容 data/labels/labels_template.csv")
    parser.add_argument("--report", type=Path, help="审计 JSON，默认和输出 CSV 同目录，后缀 .audit.json")
    parser.add_argument(
        "--mark-verified", action="store_true",
        help="仅在审核员确认活动归属、工时完整性及来源后使用。每个需求需 reviewer_id。疑义记录仍为 pending。",
    )
    args = parser.parse_args()
    report_path = args.report or args.output.with_suffix(".audit.json")
    try:
        outputs = {args.output.resolve(), report_path.resolve()}
        if len(outputs) != 2 or outputs & {args.scope.resolve(), args.worklogs.resolve()}:
            raise ValueError("输出 CSV、审计 JSON 和输入 CSV 必须使用不同路径。")
        labels, report = aggregate_worklogs(args.scope, args.worklogs, args.mark_verified)
        write_json(report_path, report)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=LABEL_FIELDS)
            writer.writeheader()
            writer.writerows(labels)
    except (OSError, ValueError, csv.Error) as error:
        parser.exit(2, f"汇总失败：{error}\n")
    print(f"标签 {report['requirements']} 条，已审核 {report['verified_requirements']} 条，"
          f"双角色标签齐全且已审核 {report['verified_both_roles']} 条。审计报告：{report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
