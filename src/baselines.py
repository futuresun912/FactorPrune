"""Reference baselines: Magnitude and Wanda.

Wanda is the rank-0 endpoint of Factor-Prune (diagonal metric, no weight
update); Magnitude is the trivial calibration-free baseline. Both are included
so the paper's central framing can be checked directly against the same harness.
"""

import torch
import torch.nn as nn


class WrappedGPT:
    """Accumulates Wanda's per-input-channel activation norm scaler_row = sum_t x_t^2."""

    def __init__(self, layer):
        self.layer = layer
        self.dev = self.layer.weight.device
        self.rows = layer.weight.data.shape[0]
        self.columns = layer.weight.data.shape[1]
        self.scaler_row = torch.zeros((self.columns), device=self.dev)
        self.nsamples = 0

    def add_batch(self, inp, out):
        if len(inp.shape) == 2:
            inp = inp.unsqueeze(0)
        tmp = inp.shape[0]
        if isinstance(self.layer, nn.Linear):
            if len(inp.shape) == 3:
                inp = inp.reshape((-1, inp.shape[-1]))
            inp = inp.t()
        self.scaler_row *= self.nsamples / (self.nsamples + tmp)
        self.nsamples += tmp
        inp = inp.type(torch.float32)
        self.scaler_row += torch.norm(inp, p=2, dim=1) ** 2 / self.nsamples


def magnitude_mask(W, sparsity, prune_n, prune_m):
    """|W| keep-mask. Weight-only, no calibration."""
    W_metric = torch.abs(W)
    if prune_n != 0:
        W_mask = torch.zeros_like(W, dtype=torch.bool)
        for ii in range(W_metric.shape[1]):
            if ii % prune_m == 0:
                tmp = W_metric[:, ii:(ii + prune_m)].float()
                W_mask.scatter_(1, ii + torch.topk(tmp, prune_m - prune_n, dim=1, largest=False)[1], True)
    else:
        thresh = torch.sort(W_metric.flatten())[0][int(W.numel() * sparsity)]
        W_mask = W_metric <= thresh
    return W_mask


def wanda_mask(W, scaler_row, sparsity, prune_n, prune_m):
    """Wanda keep-mask: metric S_ij = |W_ij| * ||x_j||_2 (= Factor-Prune at k=0, lambda=0)."""
    act = torch.sqrt(scaler_row.reshape((1, -1)))
    W_metric = torch.abs(W) * act
    W_mask = torch.zeros_like(W_metric, dtype=torch.bool)
    if prune_n != 0:
        for ii in range(W_metric.shape[1]):
            if ii % prune_m == 0:
                tmp = W_metric[:, ii:(ii + prune_m)].float()
                W_mask.scatter_(1, ii + torch.topk(tmp, prune_m - prune_n, dim=1, largest=False)[1], True)
    else:
        sort_res = torch.sort(W_metric, dim=-1, stable=True)
        indices = sort_res[1][:, :int(W_metric.shape[1] * sparsity)]
        W_mask.scatter_(1, indices, True)
    return W_mask
