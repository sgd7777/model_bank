from __future__ import annotations

from .common import FEATURE_VERSION

# These are the only learner inputs. IDs, hashes, labels and suggested-test counts are excluded.
NUMERIC = (
    "business_rule_count", "business_logic_change_count", "ui_change_count", "reporting_item_count",
    "data_exchange_item_count", "products_count", "ui_objects_count_observed", "data_paths_count_observed",
    "systems_mentioned_count", "technical_interface_count", "technical_interface_known",
    "unknown_critical_count", "has_conflict", "incomplete_source_coverage", "system_profile_known_drivers_count")
CATEGORICAL = (
    "primary_system_id", "system_lifecycle", "state_change_state", "temporal_boundary_state",
    "historical_backfill_state", "new_permission_state", "reporting_implementation_state",
    "technical_interface_state", "tests_explicit_state", "reuse_level",
    "system_architecture_type", "system_coupling_level", "release_constraint_level",
    "test_environment_availability", "automated_regression_state", "system_profile_state")
FEATURE_NAMES = NUMERIC + CATEGORICAL


def aggregate(ir: dict, system_context: dict | None = None) -> dict:
    facts = ir["facts"]
    def count(typ):
        return sum(c["type"] == typ and c["state"] == "present" for c in ir["changes"])
    systems = {name for p in ir["data_paths"] for name in p["business_path"]}
    technical = facts["technical_interface_count"]
    reuse = facts["reuse_level"]
    result = {
        "business_rule_count": sum(r["state"] == "present" for r in ir["business_rules"]), "business_logic_change_count": count("business_rule"),
        "ui_change_count": count("ui"), "reporting_item_count": count("reporting"),
        "data_exchange_item_count": count("data_exchange"), "products_count": len({p["id"] for p in ir["products"] if p["state"] == "present"}),
        "ui_objects_count_observed": count("ui"), "data_paths_count_observed": sum(p["state"] == "present" for p in ir["data_paths"]),
        "systems_mentioned_count": len(systems) if systems else int(ir["primary_system_id"] != "unknown"),
        "technical_interface_count": technical["value"],
        "technical_interface_known": int(technical["state"] in ("present", "absent")),
        "unknown_critical_count": sum(f["state"] in ("unknown", "conflict") for f in facts.values()), "has_conflict": int(bool(ir["conflicts"])),
        "incomplete_source_coverage": int(any(f in ir["review_flags"] for f in (
            "implementation_sections_missing", "redacted_figure_unavailable", "images_unread_requires_ocr", "unsupported_document_for_rule_profile"))),
        "primary_system_id": ir["primary_system_id"],
        "system_lifecycle": facts["system_lifecycle"]["value"] or "unknown",
        "state_change_state": facts["state_change"]["state"],
        "temporal_boundary_state": facts["temporal_boundary"]["state"],
        "historical_backfill_state": facts["historical_backfill"]["state"],
        "new_permission_state": facts["new_permission"]["state"],
        "reporting_implementation_state": facts["reporting_implementation"]["state"],
        "technical_interface_state": technical["state"], "tests_explicit_state": ir["tests_explicit"]["state"],
        "reuse_level": str(reuse["value"]) if reuse["state"] == "present" else reuse["state"]}
    from .system_profiles import feature_values
    result.update(feature_values(system_context))
    return {name: result[name] for name in FEATURE_NAMES}


def validate_features(row: dict) -> None:
    import math
    if set(row) != set(FEATURE_NAMES):
        raise ValueError("特征列与冻结的 features-v2 不一致。")
    for name in CATEGORICAL:
        if not isinstance(row[name], str) or not row[name]:
            raise ValueError("类别特征必须使用字符串，未知填写 unknown：" + name)
    for name in NUMERIC:
        value = row[name]
        if value is None:
            if name != "technical_interface_count":
                raise ValueError("仅明确声明的未知数值可为空：" + name)
        elif not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValueError("数值特征必须非负且有限：" + name)


def schema_dict() -> dict:
    return {"version": FEATURE_VERSION, "ordered_columns": list(FEATURE_NAMES),
            "numeric": list(NUMERIC), "categorical": list(CATEGORICAL),
            "unknown_numeric_storage": None, "learner_missing_numeric": -1,
            "missing_indicator": "technical_interface_known", "proposed_tests_are_features": False}


def learner_row(features: dict) -> dict:
    validate_features(features)
    return {k: (-1.0 if features[k] is None else features[k]) for k in FEATURE_NAMES}
