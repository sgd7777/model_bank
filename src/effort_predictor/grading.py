from __future__ import annotations

import math


def band_for_hours(hours: float | None, config: dict) -> str | None:
    if hours is None:
        return None
    if isinstance(hours, bool) or not math.isfinite(hours) or hours < 0:
        raise ValueError("标签必须是非负有限人时；空值不能当成0。")
    days = hours / config["hours_per_person_day"]
    for band in config["bands"]:
        if band["upper_days"] is None or days <= band["upper_days"]:
            return band["name"]
    raise AssertionError("缺少尾部档位")


def band_range(name: str, config: dict) -> dict:
    for i, band in enumerate(config["bands"]):
        if band["name"] == name:
            lower = 0 if i == 0 else config["bands"][i - 1]["upper_days"]
            upper = band["upper_days"]
            text = "0 人天" if name == "ZERO" else (f"大于 {lower} 人天" if upper is None else f"({lower}, {upper}] 人天")
            return {"lower_person_days": lower, "lower_inclusive": name == "ZERO",
                    "upper_person_days": upper, "upper_inclusive": upper is not None, "display": text,
                    "meaning": "预设档位边界；不是统计置信区间"}
    raise ValueError("未知档位：" + name)
