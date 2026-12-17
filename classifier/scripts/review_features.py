"""Export a human review sheet for one document, batch prediction or prepare run."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from effort_predictor.common import read_json
from effort_predictor.features import validate_features


# Observations are shown once. Unknown counts and absent features need separate review.
DIMENSIONS = (
    ("业务流程与产品范围", "business_logic_change_count products_count", "按业务目标和操作去重，产品列表不乘工时"),
    ("判断规则与例外", "business_rule_count", "区分条件、结果和例外，合并跨章节重复项"),
    ("状态与时间边界", "state_change_state temporal_boundary_state", "核对触发条件、生效范围、撤销和补偿"),
    ("页面与报表", "ui_change_count reporting_item_count reporting_implementation_state", "按页面及操作核对，查看要求不等于改造报表"),
    ("跨系统与接口", "systems_mentioned_count data_paths_count_observed data_exchange_item_count technical_interface_count technical_interface_state", "分别核实业务路径、实际受影响系统及接口契约"),
    ("数据读写与迁移", "historical_backfill_state", "另记实体、新增字段、回填、对账和回滚"),
    ("权限与审计", "new_permission_state", "另记角色、数据范围、敏感字段和审计要求"),
    ("实现与复用", "system_lifecycle reuse_level system_architecture_type system_coupling_level", "按估算时已知的组件、复用证据和依赖核对"),
    ("验收与回归", "tests_explicit_state test_environment_availability automated_regression_state", "补充边界、异常、联调、测试数据及回归范围"),
    ("上线与非功能要求", "release_constraint_level", "另记批量窗口、性能要求、灰度与回退条件"),
)
HEADER = ("需求ID", "原文SHA256", "维度", "观察值", "核对要点", "证据目录", "候选原文块", "复核状态",
          "修正值或补充事实", "原文或档案定位", "修正原因", "复核人", "复核日期")


def references(ir: dict) -> list[str]:
    """Candidate block references, aligned with DIMENSIONS. Profile evidence lives separately."""
    def changes(*kinds):
        return [row for row in ir["changes"] if row["type"] in kinds]

    def facts(*keys):
        return [ir["facts"][key] for key in keys]

    groups = (
        changes("business_rule") + ir["products"],
        ir["business_rules"],
        facts("state_change", "temporal_boundary"),
        changes("ui", "reporting") + facts("reporting_implementation"),
        changes("data_exchange") + ir["data_paths"] + facts("technical_interface_count"),
        facts("historical_backfill"),
        facts("new_permission"),
        facts("system_lifecycle", "reuse_level"),
        [ir["tests_explicit"]],
        [],
    )
    return [", ".join(sorted({ref for row in group for ref in row.get("evidence_ids", [])}))
            for group in groups]


def folders(source: Path):
    if (source / "index.json").is_file():
        entries = read_json(source / "index.json")
        return [(source / row["directory"], row["requirement_id"]) for row in entries]
    if (source / "batch_index.json").is_file():
        entries = read_json(source / "batch_index.json")["documents"]
        if any(row["status"] != "complete" for row in entries):
            raise ValueError("批次中有失败文档，请先核对 batch_index.json。")
        return [(source / row["output"], row["output"]) for row in entries]
    return [(source, None)]


def export(source: Path, output: Path) -> int:
    rows, seen = [], set()
    source = source.resolve()
    for folder, expected in folders(source):
        folder = folder.resolve()
        if not folder.is_relative_to(source):
            raise ValueError("索引指向了输入目录外的文件。")
        ir = read_json(folder / "requirement.json")
        meta = ir["metadata"]
        rid = meta["requirement_id"]
        if not rid or rid in seen or (expected is not None and expected != rid):
            raise ValueError("需求 ID 为空、重复或与索引不符。")
        seen.add(rid)
        raw = read_json(folder / "features.json")
        features = raw.get("values", raw)
        validate_features(features)
        location = folder.relative_to(source).as_posix()
        # Keep quotes, historical hours, labels and predictions out of the review sheet.
        for (name, keys, note), refs in zip(DIMENSIONS, references(ir), strict=True):
            values = " | ".join(f"{k}={features[k] if features[k] is not None else 'unknown'}"
                                for k in keys.split())
            rows.append((rid, meta["source_sha256"], name, values, note, location, refs, "待复核", "", "", "", "", ""))
    if not rows:
        raise ValueError("未找到可复核的需求。")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(HEADER)
        for row in rows:
            writer.writerow(["'" + v if v.lstrip().startswith(("=", "+", "-", "@")) else v for v in row])
    return len(seen)


def main():
    parser = argparse.ArgumentParser(description="按需求生成特征复核表，不读取工时台账。")
    parser.add_argument("--input", required=True, type=Path, help="单件、目录推断或 prepare --artifact-dir 的产物")
    parser.add_argument("--output", required=True, type=Path, help="新的 CSV 路径，避免覆盖审核记录")
    args = parser.parse_args()
    try:
        count = export(args.input, args.output)
    except FileExistsError:
        parser.error("已有同名文件，请为本轮复核选择新文件名。")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    print(f"已生成 {count} 份需求的复核表，每份 {len(DIMENSIONS)} 行。{args.output}")


if __name__ == "__main__":
    main()
