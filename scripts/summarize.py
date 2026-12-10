#!/usr/bin/env python3
"""Print a table of result records written by `main.py --save`.

    python scripts/summarize.py results/demo_prune.jsonl
    python scripts/summarize.py results/rank_selection_2to4.jsonl --select

--select applies the paper's rule: among the Factor-Prune records, pick the one
with the lowest C4-validation perplexity (never the test metric).
"""
import argparse
import json


def label(r):
    if r["prune_method"] != "factorprune":
        return r["prune_method"]
    cg = f"+CG{r['fp_cg_steps']}" if r.get("fp_cg_steps") else ""
    return f"factorprune k={r['rank']}{cg}"


def fmt(v, nd=4):
    return "-" if v is None else f"{v:.{nd}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("jsonl")
    ap.add_argument("--select", action="store_true", help="report the C4-val argmin")
    a = ap.parse_args()
    recs = [json.loads(l) for l in open(a.jsonl) if l.strip()]
    print(f"{'pattern':<13}{'method':<26}{'WikiText-2':>11}{'C4-val':>9}{'prune s':>9}{'acc':>7}")
    for r in recs:
        pat = r["sparsity_type"] if r["sparsity_type"] != "unstructured" else f"{r['sparsity_ratio']:.0%}"
        acc = (r.get("zero_shot") or {}).get("mean")
        print(f"{pat:<13}{label(r):<26}{fmt(r.get('wikitext2_ppl')):>11}{fmt(r.get('c4_val_ppl')):>9}"
              f"{fmt(r.get('total_prune_time_s'), 1):>9}{fmt(acc * 100 if acc is not None else None, 1):>7}")
    if a.select:
        cand = [r for r in recs if r["prune_method"] == "factorprune" and r.get("c4_val_ppl") is not None]
        if not cand:
            print("no Factor-Prune record with c4_val_ppl")
            return
        best = min(cand, key=lambda r: r["c4_val_ppl"])
        print(f"\nselected on C4-val: {label(best)}  (C4-val {best['c4_val_ppl']:.4f}, "
              f"WikiText-2 {fmt(best.get('wikitext2_ppl'))})")


if __name__ == "__main__":
    main()
