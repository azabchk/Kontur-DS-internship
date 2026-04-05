#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

CONFIG="${1:-configs/experiments/strong_rsft_qwen3_4b_answer_only.yaml}"
uv run --python 3.11 python -m src.cli data prepare --config "$CONFIG"
uv run --python 3.11 python -m src.cli teacher generate --config "$CONFIG"
uv run --python 3.11 python -m src.cli distill build-rsft --config "$CONFIG"
uv run --python 3.11 python -m src.cli train sft --config "$CONFIG"
