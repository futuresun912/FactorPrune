# Third-party notices

Factor-Prune is released under the MIT License (`LICENSE`). It includes code
adapted from the following projects, which remain under their own licenses.

## SparseGPT (Apache License 2.0)

- Source: https://github.com/IST-DASLab/sparsegpt (the SparseGPT authors, IST-DASLab)
- License text: `licenses/LICENSE-sparsegpt-Apache-2.0.txt`
- Used in:
  - `src/sparsegpt.py`: the SparseGPT pruning algorithm, reduced to the pruning path.
    Changes: a Cholesky jitter-retry for ill-conditioned Hessians, an optional TF32 Gram
    accumulation (off by default), docstrings and packaging.
  - `src/data.py`: the C4 / WikiText-2 loaders (from `datautils.py`). Changes: dataset
    file names for current `datasets` versions, a separate C4-validation loader.
- The same layer-capture pattern (`Catcher`) appears in `src/pruners.py`.

## Wanda (MIT License)

- Source: https://github.com/locuslab/wanda (Copyright (c) 2023 CMU Locus Lab)
- License text: `licenses/LICENSE-wanda-MIT.txt`
- Used in:
  - `src/baselines.py`: the Wanda activation-norm statistic (`WrappedGPT`) and the
    Wanda / magnitude masks.
  - `src/pruners.py`, `src/eval.py`: the calibration loop structure, `find_layers`,
    `check_sparsity` and the perplexity loop. Changes: generalized to share the loop
    across methods, a robust capture of per-layer keyword arguments for recent
    `transformers` versions.
