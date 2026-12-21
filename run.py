"""Run from any working directory without installing this project."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "research":
        from effort_predictor.research_cli import main

        raise SystemExit(main(sys.argv[2:]))
    from effort_predictor.cli import main

    raise SystemExit(main())
