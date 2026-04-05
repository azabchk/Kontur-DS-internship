#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

CONFIG="${1:-configs/experiments/smoke_sft_qwen025_05b.yaml}"

uv run --python 3.11 python -m src.cli doctor --workflow smoke --save
uv run --python 3.11 pytest tests/test_verifier.py tests/test_data_split.py tests/test_doctor.py tests/test_tracking.py
uv run --python 3.11 python -m src.cli data prepare --config "$CONFIG"

if uv run --python 3.11 python -m src.cli doctor --workflow train --strict >/dev/null 2>&1; then
  uv run --python 3.11 python -m src.cli teacher generate --config "$CONFIG"
  uv run --python 3.11 python -m src.cli distill build-sft --config "$CONFIG"
  uv run --python 3.11 python -m src.cli train sft --config "$CONFIG"
  RUN_ID="$(uv run --python 3.11 python - <<'PY'
from src.tracking.registry import load_runs
runs = load_runs()
print(runs[-1]["run_id"])
PY
)"
  uv run --python 3.11 python -m src.cli eval local --run-id "$RUN_ID" --config "$CONFIG" --skip-doctor
  uv run --python 3.11 python -m src.cli infer run --run-id "$RUN_ID" --config "$CONFIG" --skip-doctor
else
  echo "Skipping teacher/train/infer smoke because Gemma access is not available."
fi
