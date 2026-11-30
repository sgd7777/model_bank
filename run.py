"""Run from any working directory without installing this project."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from effort_predictor.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
