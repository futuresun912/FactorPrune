"""CPU unit tests for the Factor-Prune layer solver (no model download needed).

    python -m pytest tests/        # or: python tests/test_factor_prune.py
"""
import os
import sys

import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.factor_prune import FactorPrune          # noqa: E402
from src.baselines import WrappedGPT, wanda_mask  # noqa: E402


def _layer_and_data(d_in=64, d_out=48, n=2048, seed=0):
    g = torch.Generator().manual_seed(seed)
    lin = nn.Linear(d_in, d_out, bias=False)
    lin.weight.data = torch.randn(d_out, d_in, generator=g)
    # activations with a few outlier directions, like LLM layer inputs
    X = torch.randn(n, d_in, generator=g)
    X[:, :4] *= 20.0
    X += torch.randn(n, 3, generator=g) @ torch.randn(3, d_in, generator=g) * 5.0
    return lin, X


def _prune(lin, X, **kw):
    W0 = lin.weight.data.clone()
    fp = FactorPrune(lin, rank=kw.get("rank", 16), gram_tf32=False)
    for chunk in X.split(256):
        fp.add_batch(chunk.unsqueeze(0), None)
    H = fp.H.clone()
    fp.prune(**kw)
    return W0, lin.weight.data.clone(), H, fp


def _obj(W0, W, H):
    """Layer output error tr((W0-W) H (W0-W)^T) under the Gram H."""
    E = W0 - W
    return float(((E @ H) * E).sum())


def test_nm_pattern():
    lin, X = _layer_and_data()
    _, W, _, _ = _prune(lin, X, sparsity=0.5, prune_n=2, prune_m=4, rank=16)
    nz = (W != 0).reshape(W.shape[0], -1, 4).sum(-1)
    assert torch.all(nz <= 2)
    assert abs(float((W == 0).float().mean()) - 0.5) < 1e-6


def test_unstructured_sparsity():
    lin, X = _layer_and_data()
    _, W, _, _ = _prune(lin, X, sparsity=0.5, rank=16)
    assert abs(float((W == 0).float().mean()) - 0.5) < 1e-6


def test_rank0_lambda0_matches_wanda_mask():
    lin, X = _layer_and_data()
    W0 = lin.weight.data.clone()
    wg = WrappedGPT(nn.Linear(64, 48, bias=False))
    for chunk in X.split(256):
        wg.add_batch(chunk.unsqueeze(0), None)
    drop = wanda_mask(W0, wg.scaler_row, 0.5, 2, 4)
    _, W, _, fp = _prune(lin, X, sparsity=0.5, prune_n=2, prune_m=4, rank=0, percdamp=0.0)
    assert torch.equal(~fp.keep_mask, drop)
    assert torch.equal(W, W0 * fp.keep_mask)          # k=0: no weight update


def test_reconstruction_and_cg_reduce_error():
    lin, X = _layer_and_data()
    W0, W_fast, H, fp_fast = _prune(lin, X, sparsity=0.5, prune_n=2, prune_m=4, rank=16)
    lin2, _ = _layer_and_data()
    _, W_cg, _, fp_cg = _prune(lin2, X, sparsity=0.5, prune_n=2, prune_m=4, rank=16, cg_steps=10)
    assert torch.equal(fp_fast.keep_mask, fp_cg.keep_mask)   # CG changes weights, not the mask
    masked_only = _obj(W0, W0 * fp_fast.keep_mask, H)
    e_fast, e_cg = _obj(W0, W_fast, H), _obj(W0, W_cg, H)
    assert e_fast < masked_only
    assert e_cg < e_fast
    assert fp_cg.cg_iters == 10 and fp_cg.cg_frozen_rows == 0


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("ok", name)
