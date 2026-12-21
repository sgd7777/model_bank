#!/usr/bin/env bash
# The pinned wheelhouse supplements the existing GPU image. No model downloads.
set -euo pipefail
cd "$(dirname "$0")/../.."

download=()
mode=gpu
for arg in "$@"; do
  case "$arg" in
    --offline) download=() ;;
    --online) download=(--download) ;;
    --prepare-only) mode=prepare ;;
    *) echo 'Usage: bash deploy/scripts/setup_autodl.sh [--offline|--online] [--prepare-only]' >&2; exit 2 ;;
  esac
done

base="${AUTODL_PYTHON:-/root/miniconda3/bin/python3}"
wheels="${WHEEL_DIR:-$PWD/deploy/outputs/linux312}"
if [[ -z "${WHEEL_DIR:-}" && -d /root/autodl-tmp/wheelhouse312 ]]; then
    wheels=/root/autodl-tmp/wheelhouse312
fi
venv="$PWD/.venv-autodl"
python="$venv/bin/python"
export PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
unset PYTHONPATH PYTHONHOME
"$base" -I - "$mode" <<'PY'
import platform
import sys

if sys.version_info[:2] != (3, 12) or sys.platform != "linux" or platform.machine() != "x86_64":
    raise SystemExit("Use Linux x86_64 CPython 3.12 with the preinstalled CUDA image.")
import torch
if torch.__version__ != "2.8.0+cu128" or torch.version.cuda != "12.8":
    raise SystemExit(f"Expected torch 2.8.0+cu128, found {torch.__version__}. No base packages changed.")
if sys.argv[1] == "gpu":
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise SystemExit("CUDA with native BF16 is required for the full checkpoint.")
    print("CUDA and BF16 available:", torch.cuda.get_device_name(0))
else:
    print("Preparing dependencies only. CUDA devices have not been verified.")
PY

"$base" -I deploy/scripts/check_wheels.py --dir "$wheels" "${download[@]}"
if [[ ! -e "$venv" ]]; then
    "$base" -I -m venv --system-site-packages "$venv"
fi
"$python" -I - "$venv" "$base" <<'PY'
from pathlib import Path
import sys

folder, base = map(Path, sys.argv[1:])
if (folder.is_symlink() or Path(sys.prefix) != folder or sys.prefix == sys.base_prefix
        or not Path(sys._base_executable).samefile(base)
        or "include-system-site-packages = true" not in (folder / "pyvenv.cfg").read_text()):
    raise SystemExit("Existing .venv-autodl is incompatible. Preserve it and choose a clean project directory.")
PY

# Populate the venv even if the image exposes an identically versioned editable package.
PIP_CONFIG_FILE=/dev/null "$python" -I -m pip --isolated --disable-pip-version-check install \
    --no-index --no-deps --only-binary=:all: --require-hashes --force-reinstall \
    --find-links "$wheels" -r requirements-linux312.txt

"$python" -I - "$base" <<'PY'
from importlib.metadata import distribution
from pathlib import Path
import subprocess
import sys


def pip_issues(interpreter):
    cmd = [interpreter, "-I", "-m", "pip", "--disable-pip-version-check", "check"]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.stderr:
        print(result.stderr, file=sys.stderr)
    if result.returncode not in (0, 1) or (result.returncode and not result.stdout.strip()):
        raise SystemExit("pip check could not run.")
    return set(result.stdout.splitlines()) if result.returncode else set()


base, current = pip_issues(sys.argv[1]), pip_issues(sys.executable)
if current & base:
    print("Inherited base-image pip issues:", *sorted(current & base), sep="\n")
if current - base:
    print("New pip conflicts:", *sorted(current - base), sep="\n", file=sys.stderr)
    raise SystemExit(1)
for line in Path("requirements-linux312.txt").read_text().splitlines():
    if line and not line.startswith("#"):
        name, version = line.split()[0].split("==")
        dist = distribution(name)
        if dist.version != version or not Path(dist.locate_file("")).is_relative_to(sys.prefix):
            raise SystemExit(f"Expected {name}=={version} inside the project venv.")
import torch
if torch.__version__ != "2.8.0+cu128" or Path(torch.__file__).is_relative_to(sys.prefix):
    raise SystemExit("Expected the image's original torch installation.")
import accelerate, jsonschema, pypdf, sentencepiece
from sklearn.tree import DecisionTreeClassifier
from transformers import Qwen3MoeForCausalLM, XLMRobertaModel, XLMRobertaForSequenceClassification
print("Application imports OK. No new pip conflicts.")
PY

if [[ "$mode" == gpu ]]; then
    "$python" -I run.py research doctor
fi
printf 'PyCharm interpreter: %s\n' "$python"
