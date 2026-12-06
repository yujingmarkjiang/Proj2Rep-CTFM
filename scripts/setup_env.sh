#!/usr/bin/env bash
set -euo pipefail
PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"
export PIP_NO_CACHE_DIR=1
export TMPDIR="$PROJECT_DIR/.cache/tmp"
mkdir -p "$TMPDIR"
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip setuptools wheel
.venv/bin/python -m pip install -r requirements-gpu.txt --index-url https://download.pytorch.org/whl/cu130
.venv/bin/python -m pip install -r requirements.txt -c requirements-gpu.txt
.venv/bin/python -m pip check
.venv/bin/python scripts/verify_gpu.py --output results/environment/gpu_smoke.json



