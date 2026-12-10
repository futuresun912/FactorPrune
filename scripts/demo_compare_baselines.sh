#!/usr/bin/env bash
# Demo 2: Factor-Prune vs Magnitude, Wanda and SparseGPT on LLaMA-2-7B at one
# sparsity pattern (default 2:4), same calibration data and seed.
#   bash scripts/demo_compare_baselines.sh          # 2:4
#   PATTERN=4:8 bash scripts/demo_compare_baselines.sh
# Each method uses its paper setting (Factor-Prune: FAST k=768, TF32 Gram;
# SparseGPT: FP32 Gram as in its reference code). For a matched-precision timing
# comparison, add  EXTRA="--gram_precision fp32"  (or tf32) so both use the same Gram.
set -eu
cd "$(dirname "$0")/.."
PATTERN="${PATTERN:-2:4}"
MODEL="${MODEL:-NousResearch/Llama-2-7b-hf}"
OUT="${OUT:-results/compare_${PATTERN/:/to}.jsonl}"
mkdir -p "$(dirname "$OUT")"
for m in magnitude wanda sparsegpt factorprune; do
    python3 main.py --model "$MODEL" --prune_method "$m" --sparsity_type "$PATTERN" \
        --rank 768 --save "$OUT" ${EXTRA:-}
done
python3 scripts/summarize.py "$OUT"
echo
echo "Note: prune times above use each method's paper Gram precision (Factor-Prune TF32,"
echo "SparseGPT FP32), so they are NOT a matched speed comparison. For one, rerun with"
echo "EXTRA='--gram_precision tf32' (or fp32)."
