# Factor-Prune

Reference implementation of **Factor-Prune: Structured Hessians Bridge
Metric-Based and Reconstruction-Based One-Shot LLM Pruning** (AAAI 2027).

Lu Sun<sup>1,2</sup> and Motoki Shiga<sup>1,2,3</sup>

<sup>1</sup> Unprecedented-scale Data Analytics Center, Tohoku University, Sendai, Japan  
<sup>2</sup> RIKEN Center for Advanced Intelligence Project (AIP), Tokyo, Japan  
<sup>3</sup> National Institute for Materials Science (NIMS), Tsukuba, Japan
<!-- Paper link: added after the camera-ready version is published. -->

Technical appendix (derivations, proofs, implementation details, additional
results): [`paper/FactorPrune_technical_appendix.pdf`](paper/FactorPrune_technical_appendix.pdf)

This repository contains the Factor-Prune solver, the Wanda / SparseGPT /
Magnitude baselines in the same calibration harness, and a few **demo
experiments** on LLaMA-2-7B that use the paper's settings. It is a compact
reference release, not a script for reproducing every table in the paper
(see [Scope](#scope)).

## Method overview

Factor-Prune prunes each linear layer in one shot. It approximates the damped
layer Hessian `H = X Xᵀ + λI` (over `n` calibration tokens `X ∈ ℝ^{d_in×n}`) by a
**diagonal-plus-low-rank** surrogate

```
Ĥ = D + U Uᵀ ,   U ∈ ℝ^{d_in×k},   D diagonal,
```

where the columns of `U` span the top-k (outlier) eigenspace of `X Xᵀ` and
`D = diag(H) − diag(U Uᵀ)`. Both Optimal-Brain-Surgeon ingredients then become
closed-form through one `k×k` Woodbury inverse:

- **Selection.** Keep-score `S_ij = |W_ij|·√α_j`, with the outlier-corrected
  channel importance `α_j = 1 / [Ĥ⁻¹]_jj`.
- **Reconstruction (FAST).** A batched, row-decoupled weight update with one
  shared `k×k` inverse: no dense `d×d` inverse and no sequential column sweep.
- **Optional refinement (FAST+CG).** A few conjugate-gradient steps on the
  masked OBS system under the *true* damped Gram, warm-started from FAST and
  preconditioned by the surrogate inverse `(D + UUᵀ)⁻¹` on the kept support.
  The mask is unchanged. The paper uses 10 steps where C4 validation selects it.

The default path accumulates the same `O(n d²)` Gram as SparseGPT. What it
removes is SparseGPT's `O(d³)` inverse and its sequential sweep.

The rank `k` is one knob between two familiar endpoints:

| `k` | behaviour |
|-----|-----------|
| `0` | Wanda's score, no weight update (identical at `λ = 0`; the default `λ = 0.01` changes it slightly) |
| small to moderate | Factor-Prune: rank is spent on the outlier subspace |
| full rank (`U Uᵀ = X Xᵀ`) | the layer-wise OBS / SparseGPT objective |

## Repository layout

```
factor-prune/
├── main.py                       # CLI: prune + evaluate (+ JSON record)
├── src/
│   ├── factor_prune.py           # the solver: FactorPrune class, randomized eigsh, FAST, CG
│   ├── sparsegpt.py              # SparseGPT baseline (adapted, Apache-2.0)
│   ├── baselines.py              # Magnitude + Wanda (adapted, MIT)
│   ├── pruners.py                # calibration harness + per-method drivers
│   ├── data.py                   # C4 calibration, WikiText-2 / C4-validation eval sets
│   ├── eval.py                   # perplexity + 7-task zero-shot (lm-eval)
│   └── model.py                  # model / tokenizer loading
├── configs/                      # the paper's LLaMA-2-7B settings (2:4, 4:8, 50%)
├── scripts/
│   ├── demo_prune.sh             # demo 1: the three LLaMA-2-7B settings
│   ├── demo_compare_baselines.sh # demo 2: Factor-Prune vs Magnitude / Wanda / SparseGPT
│   ├── demo_rank_selection.sh    # demo 3: the rank-selection rule (C4 validation)
│   ├── summarize.py              # table / selection from result records
│   └── download_model.sh
├── paper/FactorPrune_technical_appendix.pdf
├── examples/run_factor_prune.py  # the whole workflow in one short script
└── tests/test_factor_prune.py    # CPU unit tests for the solver
```

The method itself lives in `src/factor_prune.py`. Start there.

## Installation

Python ≥ 3.10 and one CUDA GPU with about 24 GB are needed for 7B models.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt     # install the torch build that matches your CUDA first
python -m pytest tests/             # CPU unit tests, no download needed
```

Tested with Python 3.12, torch 2.11, transformers 5.5, datasets 4.8 and
lm-eval 0.4.11. The default model is a fully open LLaMA-2-7B mirror (no gated
license):

```bash
bash scripts/download_model.sh      # NousResearch/Llama-2-7b-hf
```

C4 (one training shard for calibration, one validation shard for evaluation)
and WikiText-2 download automatically on first use.

## Demo experiments

All demos use 128 C4 calibration sequences of 2,048 tokens and seed 0, and they
report WikiText-2 (test) and C4 (validation) perplexity. Records are appended to
`results/*.jsonl`. Set `MODEL=...` to try another HuggingFace causal LM.

### 1. The paper's LLaMA-2-7B settings

```bash
bash scripts/demo_prune.sh          # or: python main.py --config configs/llama2_7b_2to4.yaml
```

| config | setting (selected on C4 validation) | WikiText-2 (seed 0) | C4-val (seed 0) | paper WikiText-2, 3-seed mean |
|---|---|---|---|---|
| `llama2_7b_2to4.yaml` | 2:4, FAST k=768 | 9.02 | 11.51 | 9.05 ± 0.03 |
| `llama2_7b_4to8.yaml` | 4:8, FAST k=768 | 7.74 | 10.18 | 7.76 ± 0.01 |
| `llama2_7b_50unstructured.yaml` | 50%, FAST k=768 + CG10 | 6.95 | 9.15 | 6.97 ± 0.02 |

The seed-0 values match the paper's seed-0 records to four decimals on our GPU
(RTX PRO 6000, torch 2.11).

Add `--eval_zero_shot` for the 7-task zero-shot accuracy (BoolQ, RTE, HellaSwag,
WinoGrande, ARC-e, ARC-c, OpenBookQA; needs `lm-eval`). On the 2:4 setting the
seed-0 mean is 52.3 (paper 3-seed mean 52.0 ± 0.6).

### 2. Comparison with the baselines

```bash
bash scripts/demo_compare_baselines.sh          # PATTERN=4:8 for 4:8
```

LLaMA-2-7B, 2:4, seed 0 (dense: 5.47):

| method | WikiText-2 | paper, 3-seed mean |
|---|---|---|
| Magnitude | 37.8 | – |
| Wanda | 12.13 | 12.14 ± 0.01 |
| SparseGPT | 10.80 | 10.95 ± 0.21 |
| **Factor-Prune (k=768)** | **9.02** | **9.05 ± 0.03** |

### 3. Rank selection

```bash
bash scripts/demo_rank_selection.sh             # PATTERN=unstructured for 50%
```

This prunes the six candidates of the paper's selection rule (FAST at
k ∈ {128, 256, 512, 768}; FAST+CG10 at k = 128 and 768), scores each on **C4
validation** perplexity and picks the lowest. WikiText-2 is reported but never
used for selection. On LLaMA-2-7B 2:4 (seed 0):

| candidate | k=128 | k=256 | k=512 | k=768 | k=128+CG10 | k=768+CG10 |
|---|---|---|---|---|---|---|
| C4-val | 12.78 | 12.14 | 11.74 | **11.51** | 12.84 | 12.71 |
| WikiText-2 | 9.89 | 9.51 | 9.23 | 9.02 | 10.49 | 10.40 |

The rule picks FAST k=768. CG does not help on this cell; C4 validation selects
it for others, such as the 50% setting above.

Small run-to-run differences (a few 0.01 PPL on 7B) come from GPU
nondeterminism in the calibration forward passes, even with a fixed seed.

## Speed

`total_prune_time_s` in each record is the wall-clock time of the whole prune
call (calibration forward passes, Gram accumulation, solve, propagation), not
including evaluation.

Timing comparisons are only fair at **matched Gram precision**. By default each
method uses its paper setting: Factor-Prune accumulates its Gram in TF32 and
SparseGPT in FP32, as in its reference code. For a matched comparison pass
`--gram_precision tf32` (or `fp32`) so that both use the same precision. In the
paper's matched, quiet-GPU measurements (RTX PRO 6000), the Table 1 settings
prune 1.2–1.7× faster than SparseGPT in TF32 and 1.2–1.5× in FP32. For
LLaMA-2-7B 2:4 (k=768) that is 104 s vs 178 s in TF32; this release measured
100 s vs 175 s (`--gram_precision tf32`). The CG-refined settings are at the low
end of the range. With the default precisions, SparseGPT takes about 218 s
because its Gram is FP32, so that pairing is not a matched comparison.

## Key arguments

| argument | default | meaning |
|---|---|---|
| `--prune_method` | `factorprune` | `factorprune`, `wanda`, `sparsegpt`, `magnitude` |
| `--sparsity_type` | `2:4` | `unstructured` or `N:M` (`2:4`, `4:8`) |
| `--sparsity_ratio` | `0.5` | unstructured sparsity (N:M is 50% by construction) |
| `--rank` | `768` | low-rank width `k` |
| `--fp_mode` | `fast` | `fast` (paper) or `exact` (per-row inverse; slower, not used in the paper's tables) |
| `--fp_cg_steps` | `0` | CG refinement steps on the true Gram (`10` in the paper's CG settings) |
| `--fp_cg_precond` | `lowrank` | CG preconditioner: surrogate inverse (paper) or `jacobi` |
| `--fp_lambda` | `0.01` | damping as a fraction of the mean Gram diagonal (also SparseGPT's) |
| `--gram_precision` | per method | set `tf32`/`fp32` to use one Gram precision for all methods |
| `--ppl_datasets` | `wikitext2,c4_val` | perplexity sets to evaluate |
| `--eval_zero_shot` | off | 7-task zero-shot accuracy (lm-eval, batch size 16) |
| `--zero_shot_limit` | none | examples per task, for a quick smoke test |
| `--nsamples` / `--seed` | `128` / `0` | calibration sequences / seed |
| `--save` | none | append a JSON record per run |
| `--config` | none | YAML/JSON file with defaults for any argument |

## Scope

This release covers the method and the demos above on single-GPU models (7B to
13B; LLaMA-2-13B needs a ~40 GB GPU). The paper's full experiments used a
larger research codebase that is **not** included here: the 70B/72B runs (with
CPU offloading), the RIA and Pruner-Zero baselines, and the seed/table
aggregation. The solver in `src/factor_prune.py` is numerically the same FAST
and CG path that produced the paper's numbers.

## License

MIT (see `LICENSE`). `src/sparsegpt.py` and parts of `src/data.py` are adapted
from [SparseGPT](https://github.com/IST-DASLab/sparsegpt) (Apache-2.0), and
`src/baselines.py` and the evaluation loop from
[Wanda](https://github.com/locuslab/wanda) (MIT). See `THIRD_PARTY_NOTICES.md`.

## Citation

If you use this code, please cite:

```bibtex
@inproceedings{sun2027factorprune,
  title     = {Factor-Prune: Structured Hessians Bridge Metric-Based and Reconstruction-Based One-Shot {LLM} Pruning},
  author    = {Sun, Lu and Shiga, Motoki},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```
