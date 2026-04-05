#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

RUN_ID="${1:?run id is required}"
CONFIG="${2:-}"
if [[ -n "$CONFIG" ]]; then
  uv run --python 3.11 python -m src.cli eval local --run-id "$RUN_ID" --config "$CONFIG"
else
  uv run --python 3.11 python -m src.cli eval local --run-id "$RUN_ID"
fi
