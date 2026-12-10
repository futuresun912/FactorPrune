#!/usr/bin/env bash
# Demo 1: prune LLaMA-2-7B with the paper's Table 1 Factor-Prune settings at
# 2:4, 4:8 and 50% unstructured, reporting WikiText-2 and C4-validation perplexity.
# One ~24 GB GPU; a few minutes per run (plus evaluation).
#   bash scripts/demo_prune.sh              # all three
#   bash scripts/demo_prune.sh 2to4         # one of: 2to4 4to8 50unstructured
#   EXTRA=--eval_zero_shot bash scripts/demo_prune.sh 2to4   # add zero-shot accuracy
set -eu
cd "$(dirname "$0")/.."
OUT="${OUT:-results/demo_prune.jsonl}"
mkdir -p "$(dirname "$OUT")"
for c in ${1:-2to4 4to8 50unstructured}; do
    python3 main.py --config "configs/llama2_7b_${c}.yaml" --save "$OUT" ${MODEL:+--model "$MODEL"} ${EXTRA:-}
done
python3 scripts/summarize.py "$OUT"
