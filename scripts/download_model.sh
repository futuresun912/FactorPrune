#!/usr/bin/env bash
# Pre-download a supported model into the HuggingFace cache so the pruning run
# doesn't have to fetch it. Default is a fully-open LLaMA-2-7B mirror (no gated
# license, no token required).
#
# Usage:  bash scripts/download_model.sh [MODEL_ID]
set -eu
MODEL="${1:-NousResearch/Llama-2-7b-hf}"
echo "downloading $MODEL into the HF cache (${HF_HOME:-$HOME/.cache/huggingface}) ..."
python3 - "$MODEL" <<'PY'
import sys
from huggingface_hub import snapshot_download
mid = sys.argv[1]
path = snapshot_download(mid, ignore_patterns=["*.bin"] )  # prefer safetensors
print("downloaded to:", path)
PY
echo "done."
