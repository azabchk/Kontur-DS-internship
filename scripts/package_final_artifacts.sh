#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

RUN_ID="${1:?run id is required}"
uv run --python 3.11 python -m src.cli package final --run-id "$RUN_ID"
