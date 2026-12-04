#!/usr/bin/env bash
# Verify the Docker-free prepared run. Never launches training or downloads weights.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PYTHON="${GRPO_PYTHON:-/.platform/state/venvs/python-fixer-sft-20261201/bin/python}"
if [ ! -x "$PYTHON" ]; then
  echo 'BLOCKED: set GRPO_PYTHON to a Python environment installed from requirements-train.lock.' >&2
  exit 2
fi
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export PYTHONDONTWRITEBYTECODE=1
if [ "${1:-}" = '--install-runtime' ]; then
  "$PYTHON" scripts/install_wasi_runtime.py
fi
"$PYTHON" scripts/train_grpo.py --check
