#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
mode="${1:-gpu}"
if [[ "$mode" != "gpu" && "$mode" != "--prepare-only" ]]; then
  printf '%s\n' 'Usage: bash deploy/scripts/setup_autodl.sh [--prepare-only]'
  exit 2
fi
python - "$mode" <<'PY'
import sys,torch
assert sys.version_info[:2] in ((3,11),(3,12)), 'Select a Python 3.11/3.12 CUDA PyTorch image.'
assert torch.version.cuda is not None, 'Select a CUDA PyTorch image, not a CPU torch image.'
if sys.argv[1] != '--prepare-only':
    assert torch.cuda.is_available(), 'Start GPU mode before inference/training.'
    x=torch.ones(1,device='cuda')
    print('CUDA image verified:',torch.__version__,torch.cuda.get_device_name(0))
else:
    print('Preparing files only; GPU execution has NOT been verified.')
PY
python -m venv .venv-autodl --system-site-packages
.venv-autodl/bin/python -m pip install -r requirements-autodl.txt -e . --no-build-isolation
.venv-autodl/bin/python -m pip check
.venv-autodl/bin/python -X utf8 run.py doctor --check-imports --probe-cuda
printf '%s\n' 'Ready. Download the fixed HF base with .venv-autodl/bin/python deploy/scripts/download_hf_model.py'
