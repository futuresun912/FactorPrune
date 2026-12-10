#!/usr/bin/env bash
# Demo 3: the paper's rank-selection rule on one model/pattern. Six candidates
# (FAST k in {128, 256, 512, 768}; FAST+CG10 at k=128 and k=768) are pruned and
# scored on C4 validation perplexity; the lowest wins. WikiText-2 (the test
# metric) is reported but never used for selection.
#   bash scripts/demo_rank_selection.sh                 # LLaMA-2-7B, 2:4
#   PATTERN=unstructured bash scripts/demo_rank_selection.sh
set -eu
cd "$(dirname "$0")/.."
PATTERN="${PATTERN:-2:4}"
MODEL="${MODEL:-NousResearch/Llama-2-7b-hf}"
OUT="${OUT:-results/rank_selection_${PATTERN/:/to}.jsonl}"
mkdir -p "$(dirname "$OUT")"
run() { python3 main.py --model "$MODEL" --prune_method factorprune --sparsity_type "$PATTERN" \
            --sparsity_ratio 0.5 --save "$OUT" "$@"; }
for k in 128 256 512 768; do run --rank "$k"; done
for k in 128 768; do run --rank "$k" --fp_cg_steps 10 --fp_cg_precond lowrank; done
python3 scripts/summarize.py "$OUT" --select
