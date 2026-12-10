#!/usr/bin/env python3
"""Factor-Prune command-line entry point.

Prune a causal-LM one-shot with Factor-Prune (or a baseline), then evaluate
WikiText-2 and C4-validation perplexity and, optionally, 7-task zero-shot accuracy.

Examples
--------
# Factor-Prune, 2:4 semi-structured, rank k=768 (the paper's LLaMA-2-7B 2:4 setting)
python main.py --model NousResearch/Llama-2-7b-hf \
    --prune_method factorprune --sparsity_type 2:4 --rank 768

# 50% unstructured with 10 CG refinement steps, from a config file
python main.py --config configs/llama2_7b_50unstructured.yaml

# a baseline for comparison
python main.py --model NousResearch/Llama-2-7b-hf \
    --prune_method sparsegpt --sparsity_type 2:4
"""

import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.data import set_seed
from src.model import get_llm, get_tokenizer
from src.pruners import PRUNERS, check_sparsity
from src.eval import eval_ppl, eval_zero_shot


def parse_args():
    p = argparse.ArgumentParser(description="Factor-Prune: one-shot LLM pruning")
    p.add_argument("--config", type=str, default=None,
                   help="optional YAML/JSON file supplying defaults for any argument below")
    # model / data
    p.add_argument("--model", type=str, help="HF model id or local path")
    p.add_argument("--cache_dir", type=str, default=None,
                   help="HF cache dir (default: $HF_HOME / ~/.cache/huggingface)")
    p.add_argument("--dtype", type=str, default="float16", choices=["float16", "bfloat16"])
    p.add_argument("--seqlen", type=int, default=2048)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--nsamples", type=int, default=128, help="number of calibration sequences")
    # sparsity
    p.add_argument("--prune_method", type=str, default="factorprune",
                   choices=list(PRUNERS.keys()))
    p.add_argument("--sparsity_type", type=str, default="2:4",
                   help="'unstructured' or 'N:M' (e.g. 2:4, 4:8)")
    p.add_argument("--sparsity_ratio", type=float, default=0.5,
                   help="unstructured sparsity in [0,1); ignored for N:M")
    # Factor-Prune knobs
    p.add_argument("--rank", type=int, default=768,
                   help="low-rank factor width k (0 ~ Wanda; larger -> closer to the SparseGPT objective)")
    p.add_argument("--fp_mode", type=str, default="fast", choices=["fast", "exact"],
                   help="'fast' (shared k x k inverse) or 'exact' (per-row inverse)")
    p.add_argument("--fp_lambda", type=float, default=0.01,
                   help="ridge damping as a fraction of the mean Gram diagonal (also SparseGPT's percdamp)")
    p.add_argument("--fp_cg_steps", type=int, default=0,
                   help="FAST+CG: CG refinement steps on the true Gram (0 = off; the paper uses 10)")
    p.add_argument("--fp_cg_precond", type=str, default="lowrank", choices=["lowrank", "jacobi"],
                   help="CG preconditioner: surrogate inverse (paper) or Jacobi")
    p.add_argument("--gram_precision", type=str, default=None, choices=["tf32", "fp32"],
                   help="Gram accumulation precision. Default: each method's paper setting "
                        "(Factor-Prune TF32, SparseGPT FP32 as in its reference code). Setting it "
                        "applies the same precision to both, for matched-precision timing.")
    # eval / output
    p.add_argument("--ppl_datasets", type=str, default="wikitext2,c4_val",
                   help="comma-separated perplexity sets: wikitext2, c4_val")
    p.add_argument("--eval_zero_shot", action="store_true",
                   help="also run 7-task zero-shot accuracy (needs lm-eval)")
    p.add_argument("--zero_shot_limit", type=int, default=None,
                   help="cap examples/task for a quick zero-shot smoke test")
    p.add_argument("--zero_shot_batch_size", type=int, default=16,
                   help="lm-eval batch size (the paper used 16)")
    p.add_argument("--save", type=str, default=None,
                   help="optional path to append a JSON result record")
    p.add_argument("--save_model", type=str, default=None,
                   help="optional dir to save the pruned model + tokenizer")

    args = p.parse_args()
    if args.config:
        _apply_config(args, p)
    if not args.model:
        p.error("--model is required (on the command line or in --config)")
    args.fp_gram_precision = args.gram_precision or "tf32"
    args.sgpt_gram_precision = args.gram_precision or "fp32"
    return args


def _apply_config(args, parser):
    """Fill any argument not explicitly passed on the command line from a config file."""
    with open(args.config) as f:
        if args.config.endswith((".yaml", ".yml")):
            import yaml
            cfg = yaml.safe_load(f)
        else:
            cfg = json.load(f)
    passed = {a.lstrip("-").split("=")[0] for a in sys.argv[1:] if a.startswith("--")}
    for k, v in (cfg or {}).items():
        if k not in passed and hasattr(args, k):
            setattr(args, k, v)


def parse_sparsity(args):
    """Return (prune_n, prune_m). N:M -> (n, m); unstructured -> (0, 0)."""
    if args.sparsity_type == "unstructured":
        return 0, 0
    try:
        n, m = (int(x) for x in args.sparsity_type.split(":"))
    except Exception:
        raise ValueError(f"bad --sparsity_type {args.sparsity_type!r}; use 'unstructured' or 'N:M'")
    args.sparsity_ratio = 0.5   # N:M is 50% by construction
    return n, m


def main():
    args = parse_args()
    set_seed(args.seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    prune_n, prune_m = parse_sparsity(args)

    print(f"loading {args.model}")
    model = get_llm(args.model, cache_dir=args.cache_dir, seqlen=args.seqlen, dtype=args.dtype)
    tokenizer = get_tokenizer(args.model, cache_dir=args.cache_dir)

    is_fp = args.prune_method == "factorprune"
    total_prune_time = None
    actual = 0.0
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    if args.sparsity_ratio > 0 or prune_n > 0:
        desc = args.sparsity_type if prune_n else f"{args.sparsity_ratio:.0%} unstructured"
        extra = ""
        if is_fp:
            extra = f" rank={args.rank}" + (f" +CG{args.fp_cg_steps}" if args.fp_cg_steps else "")
        print(f"pruning: {args.prune_method}  {desc}{extra}")
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        tick = time.time()
        PRUNERS[args.prune_method](args, model, tokenizer, device,
                                   prune_n=prune_n, prune_m=prune_m)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        total_prune_time = time.time() - tick
        actual = check_sparsity(model)
        print(f"actual sparsity {actual:.4f}")
        print(f"total prune time {total_prune_time:.1f}s (calibration + statistics + solve + propagation)")
    else:
        print("sparsity 0 -> dense (no pruning)")
    peak_gb = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else None

    ppls = {}
    for ds in [d.strip() for d in args.ppl_datasets.split(",") if d.strip()]:
        ppls[ds] = eval_ppl(model, tokenizer, device, dataset=ds)
        print(f"{ds} perplexity: {ppls[ds]:.4f}")

    record = {
        "model": args.model, "prune_method": args.prune_method,
        "sparsity_type": args.sparsity_type, "sparsity_ratio": args.sparsity_ratio,
        "actual_sparsity": round(actual, 4),
        "rank": args.rank if is_fp else None,
        "fp_mode": args.fp_mode if is_fp else None,
        "fp_cg_steps": args.fp_cg_steps if is_fp else None,
        "fp_cg_precond": args.fp_cg_precond if is_fp and args.fp_cg_steps else None,
        "fp_lambda": args.fp_lambda,
        "gram_precision": (args.fp_gram_precision if is_fp else
                           args.sgpt_gram_precision if args.prune_method == "sparsegpt" else None),
        "nsamples": args.nsamples, "seed": args.seed,
        "wikitext2_ppl": ppls.get("wikitext2"), "c4_val_ppl": ppls.get("c4_val"),
        "total_prune_time_s": total_prune_time,
        "solver_time_s": getattr(model, "_prune_time", None) if is_fp else None,
        "peak_gpu_mem_gb": peak_gb,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "torch": torch.__version__,
    }

    if args.eval_zero_shot:
        print("\nrunning 7-task zero-shot evaluation")
        accs = eval_zero_shot(model, tokenizer, limit=args.zero_shot_limit,
                              batch_size=args.zero_shot_batch_size)
        record["zero_shot"] = accs
        print("zero-shot accuracy:")
        for t, v in accs.items():
            print(f"  {t:16s} {v*100:.2f}")

    if args.save_model:
        os.makedirs(args.save_model, exist_ok=True)
        model.save_pretrained(args.save_model)
        tokenizer.save_pretrained(args.save_model)
        print(f"saved pruned model to {args.save_model}")

    if args.save:
        with open(args.save, "a") as f:
            f.write(json.dumps(record) + "\n")
        print(f"appended result to {args.save}")


if __name__ == "__main__":
    main()
