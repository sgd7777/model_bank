import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from effort_predictor.public_data import import_pure


def main() -> None:
    section_data = ROOT / "data/real/data"
    parser = argparse.ArgumentParser(description="导入 PURE XML，输出待审核候选与空工时标签。")
    parser.add_argument("--input", type=Path, default=section_data / "public_sources/PURE/XMLZIPFile")
    parser.add_argument("--output", type=Path, default=section_data / "public_candidates")
    args = parser.parse_args()
    print(json.dumps(import_pure(args.input, args.output), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
