from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
SCHEMA_VERSION = "req-effort-v1"
FEATURE_VERSION = "features-v2"
PARSER_VERSION = "source-parser-v2"
EXTRACTOR_VERSION = "rules-v1"


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


def load_config(path: Path | None = None) -> dict:
    cfg = read_json(path or ROOT / "configs/default.json")
    uppers = [b["upper_days"] for b in cfg["bands"][:-1]]
    names = [b["name"] for b in cfg["bands"]]
    if (cfg["hours_per_person_day"] <= 0 or len(set(names)) != len(names)
            or cfg["bands"][0] != {"name": "ZERO", "upper_days": 0}
            or cfg["bands"][-1]["upper_days"] is not None
            or any(x is None for x in uppers)
            or any(a >= b for a, b in zip(uppers, uppers[1:]))):
        raise ValueError("档位必须从 ZERO=0 开始，边界严格递增，最后一档上界为 null。")
    return cfg


def pipeline_fingerprint(provenance: dict, system_catalog_sha256: str = "none") -> str:
    # Label thresholds and learner parameters have a separate model config fingerprint.
    return digest({"parser": PARSER_VERSION, "schema": SCHEMA_VERSION,
                   "feature": FEATURE_VERSION, "provenance": provenance, "system_catalog_sha256": system_catalog_sha256,
                   "implementation": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                      for p in (ROOT / "src/effort_predictor").glob("*.py")}})


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(s) for s in path.read_text(encoding="utf-8-sig").splitlines() if s.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n" for r in rows), encoding="utf-8")
