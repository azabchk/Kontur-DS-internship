#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

CONFIG="${1:-configs/experiments/smoke_sft_qwen025_05b.yaml}"
uv run --python 3.11 python -m src.cli teacher generate --config "$CONFIG"
