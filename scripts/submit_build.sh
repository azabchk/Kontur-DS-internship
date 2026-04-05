#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

RUN_ID="${1:?run id is required}"
CONFIG="${2:-configs/experiments/fast_sft_qwen3_4b_answer_only.yaml}"
uv run --python 3.11 python -m src.cli submit build --run-id "$RUN_ID" --config "$CONFIG"
