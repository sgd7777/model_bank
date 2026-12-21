"""PyCharm entry point using the server's isolated Python when available."""
import os
from pathlib import Path
import sys

root = Path(__file__).resolve().parents[2]
isolated = root / ".venv-autodl/bin/python"
interpreter = isolated if os.name == "posix" and isolated.is_file() else sys.executable
os.execv(interpreter, [str(interpreter), str(root / "run.py"), "research", *sys.argv[1:]])
