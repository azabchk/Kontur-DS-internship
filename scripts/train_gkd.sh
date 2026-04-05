#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

CONFIG="${1:-configs/experiments/upgrade_rsft_qwen3_8b_answer_only.yaml}"
uv run --python 3.11 python -m src.cli train gkd --config "$CONFIG"
