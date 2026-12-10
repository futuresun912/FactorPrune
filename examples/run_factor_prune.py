#!/usr/bin/env python3
"""Self-contained example: prune one model with Factor-Prune and print perplexity.

This mirrors what `main.py` does, but as a short, readable script that shows the
full workflow in one place -- load, prune, evaluate. Run from the repo root:

    python examples/run_factor_prune.py
"""

import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data import set_seed
from src.model import get_llm, get_tokenizer
from src.pruners import prune_factorprune, check_sparsity
from src.eval import eval_ppl


class Args:
    """Minimal stand-in for the argparse namespace the drivers expect."""
    model = os.environ.get("MODEL", "NousResearch/Llama-2-7b-hf")
    cache_dir = None
    dtype = "float16"
    seqlen = 2048
    seed = 0
    nsamples = 128
    sparsity_ratio = 0.5      # 50% (2:4 is 50% by construction)
    rank = 768                # low-rank factor width k (the paper's LLaMA-2-7B 2:4 setting)
    fp_mode = "fast"          # "fast" (paper) or "exact"
    fp_lambda = 0.01          # ridge damping
    fp_cg_steps = 0           # >0: FAST+CG refinement steps (the paper uses 10 where selected)
    fp_cg_precond = "lowrank"
    fp_gram_precision = "tf32"  # Gram accumulation: "tf32" (paper) or "fp32"


def main():
    args = Args()
    set_seed(args.seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    print(f"loading {args.model}")
    model = get_llm(args.model, cache_dir=args.cache_dir, seqlen=args.seqlen, dtype=args.dtype)
    tokenizer = get_tokenizer(args.model, cache_dir=args.cache_dir)

    # Prune to 2:4 (N=2 of every M=4 consecutive input channels kept).
    print(f"pruning with Factor-Prune (2:4, rank={args.rank}, mode={args.fp_mode})")
    prune_factorprune(args, model, tokenizer, device, prune_n=2, prune_m=4)
    print(f"actual sparsity {check_sparsity(model):.4f}")

    ppl = eval_ppl(model, tokenizer, device)
    print(f"\nWikiText-2 perplexity: {ppl:.4f}")
    print("(reference, seed 0: dense 5.47, Wanda 12.13, SparseGPT 10.80, Factor-Prune k=768 9.02)")


if __name__ == "__main__":
    main()
