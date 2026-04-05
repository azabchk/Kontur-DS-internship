#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

PYTHON_BIN="${PYTHON_BIN:-python3.11}"
TORCH_INDEX_URL="${TORCH_INDEX_URL:-}"
INSTALL_GPU_EXTRAS="${INSTALL_GPU_EXTRAS:-0}"
INSTALL_NOTEBOOKS="${INSTALL_NOTEBOOKS:-0}"

if [[ -z "$TORCH_INDEX_URL" ]]; then
  if command -v nvidia-smi >/dev/null 2>&1; then
    TORCH_INDEX_URL="https://download.pytorch.org/whl/cu121"
  else
    TORCH_INDEX_URL="https://download.pytorch.org/whl/cpu"
  fi
fi

uv venv --python "$PYTHON_BIN"
uv pip install --python .venv/bin/python --index-url "$TORCH_INDEX_URL" torch torchvision torchaudio
uv pip install --python .venv/bin/python \
  packaging \
  pandas \
  pyarrow \
  pyyaml \
  requests \
  tqdm \
  accelerate \
  datasets \
  huggingface_hub \
  peft \
  safetensors \
  scikit-learn \
  transformers \
  trl \
  pytest \
  pytest-cov \
  ruff

if [[ "$INSTALL_GPU_EXTRAS" == "1" ]]; then
  uv pip install --python .venv/bin/python bitsandbytes
fi

if [[ "$INSTALL_NOTEBOOKS" == "1" ]]; then
  uv pip install --python .venv/bin/python ipykernel jupyterlab matplotlib seaborn
fi

echo "Environment ready in $ROOT_DIR/.venv"
