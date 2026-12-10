"""Calibration harness + per-method drivers.

One shared loop captures the input to each decoder layer, streams the
calibration set through the layer to accumulate per-linear statistics
(Gram / activation norms), prunes every linear, then propagates the pruned
layer's output to the next layer. Supported methods: magnitude, wanda,
sparsegpt, factorprune.
"""

import torch
import torch.nn as nn

from .data import get_loaders
from .factor_prune import FactorPrune
from .sparsegpt import SparseGPT
from .baselines import WrappedGPT, magnitude_mask, wanda_mask


def find_layers(module, layers=[nn.Linear], name=''):
    if type(module) in layers:
        return {name: module}
    res = {}
    for name1, child in module.named_children():
        res.update(find_layers(
            child, layers=layers, name=name + '.' + name1 if name != '' else name1))
    return res


def check_sparsity(model):
    use_cache = model.config.use_cache
    model.config.use_cache = False
    layers = model.model.layers
    count = 0
    total_params = 0
    for i in range(len(layers)):
        subset = find_layers(layers[i])
        for name in subset:
            W = subset[name].weight.data
            count += (W == 0).sum().item()
            total_params += W.numel()
    model.config.use_cache = use_cache
    return float(count) / total_params


def _move_kwargs(kwargs, dev):
    out = {}
    for k, v in kwargs.items():
        if torch.is_tensor(v):
            out[k] = v.to(dev)
        elif isinstance(v, (tuple, list)) and len(v) and torch.is_tensor(v[0]):
            out[k] = type(v)(x.to(dev) if torch.is_tensor(x) else x for x in v)
        else:
            out[k] = v
    return out


def _run_layer(layer, inp, kwargs):
    """Run one decoder layer, returning the hidden-state tensor whether the
    layer returns a tuple or a bare tensor."""
    out = layer(inp, **kwargs)
    return out[0] if isinstance(out, tuple) else out


@torch.no_grad()
def prepare_calibration_input(model, dataloader, device, nsamples):
    """Capture the inputs to the first decoder layer and the full set of
    per-layer keyword arguments (attention_mask, position_ids,
    position_embeddings, ...). Capturing all kwargs keeps this robust across
    transformers versions (e.g. rotary position_embeddings moved to the model
    level in transformers 5.x)."""
    use_cache = model.config.use_cache
    model.config.use_cache = False
    layers = model.model.layers

    dtype = next(iter(model.parameters())).dtype
    inps = torch.zeros((nsamples, model.seqlen, model.config.hidden_size),
                       dtype=dtype, device=device)
    inps.requires_grad = False
    cache = {'i': 0, 'kwargs': {}}

    class Catcher(nn.Module):
        def __init__(self, module):
            super().__init__()
            self.module = module

        def forward(self, inp, **kwargs):
            inps[cache['i']] = inp
            cache['i'] += 1
            cache['kwargs'] = {k: v for k, v in kwargs.items()
                               if k not in ("past_key_values", "use_cache", "cache_position")}
            raise ValueError

    layers[0] = Catcher(layers[0])
    for batch in dataloader:
        try:
            model(batch[0].to(device))
        except ValueError:
            pass
    layers[0] = layers[0].module

    outs = torch.zeros_like(inps)
    model.config.use_cache = use_cache
    return inps, outs, cache['kwargs']


# --------------------------------------------------------------------------- #
#  Magnitude (calibration-free)
# --------------------------------------------------------------------------- #
@torch.no_grad()
def prune_magnitude(args, model, tokenizer, device, prune_n=0, prune_m=0):
    layers = model.model.layers
    for i in range(len(layers)):
        subset = find_layers(layers[i])
        for name in subset:
            W = subset[name].weight.data
            W[magnitude_mask(W, args.sparsity_ratio, prune_n, prune_m)] = 0


# --------------------------------------------------------------------------- #
#  Wanda + Factor-Prune + SparseGPT (share the calibration loop)
# --------------------------------------------------------------------------- #
@torch.no_grad()
def _calibrate_and_prune(args, model, tokenizer, device, prune_n, prune_m, make_wrappers, prune_one):
    dataloader, _ = get_loaders("c4", nsamples=args.nsamples, seed=args.seed,
                                seqlen=model.seqlen, tokenizer=tokenizer)
    use_cache = model.config.use_cache
    model.config.use_cache = False
    layers = model.model.layers

    inps, outs, layer_kwargs = prepare_calibration_input(model, dataloader, device, args.nsamples)

    total_prune_time = 0.0
    for i in range(len(layers)):
        layer = layers[i]
        subset = find_layers(layer)
        wrappers = make_wrappers(subset)

        def add_batch(name):
            def tmp(_, inp, out):
                wrappers[name].add_batch(inp[0].data, out.data)
            return tmp

        handles = [subset[name].register_forward_hook(add_batch(name)) for name in wrappers]
        for j in range(args.nsamples):
            outs[j] = _run_layer(layer, inps[j].unsqueeze(0), layer_kwargs)
        for h in handles:
            h.remove()

        for name in subset:
            print(f"  pruning layer {i} {name}")
            total_prune_time += prune_one(subset, wrappers, name, prune_n, prune_m)

        for j in range(args.nsamples):
            outs[j] = _run_layer(layer, inps[j].unsqueeze(0), layer_kwargs)
        inps, outs = outs, inps
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    model.config.use_cache = use_cache
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    model._prune_time = total_prune_time
    print(f"[prune] total reconstruction time {total_prune_time:.2f}s")


def prune_wanda(args, model, tokenizer, device, prune_n=0, prune_m=0):
    def make(subset):
        return {name: WrappedGPT(subset[name]) for name in subset}

    def prune_one(subset, wrappers, name, pn, pm):
        W = subset[name].weight.data
        W[wanda_mask(W, wrappers[name].scaler_row, args.sparsity_ratio, pn, pm)] = 0
        return 0.0

    _calibrate_and_prune(args, model, tokenizer, device, prune_n, prune_m, make, prune_one)


def prune_sparsegpt(args, model, tokenizer, device, prune_n=0, prune_m=0):
    def make(subset):
        return {name: SparseGPT(subset[name], gram_tf32=(args.sgpt_gram_precision == "tf32"))
                for name in subset}

    def prune_one(subset, wrappers, name, pn, pm):
        wrappers[name].fasterprune(args.sparsity_ratio, prune_n=pn, prune_m=pm,
                                   percdamp=args.fp_lambda)
        wrappers[name].free()
        return 0.0

    _calibrate_and_prune(args, model, tokenizer, device, prune_n, prune_m, make, prune_one)


def prune_factorprune(args, model, tokenizer, device, prune_n=0, prune_m=0):
    def make(subset):
        return {name: FactorPrune(subset[name], rank=args.rank,
                                  gram_tf32=(args.fp_gram_precision == "tf32"))
                for name in subset}

    def prune_one(subset, wrappers, name, pn, pm):
        fp = wrappers[name]
        fp.prune(args.sparsity_ratio, prune_n=pn, prune_m=pm, rank=args.rank,
                 percdamp=args.fp_lambda, mode=args.fp_mode, seed=args.seed,
                 cg_steps=args.fp_cg_steps, cg_precond=args.fp_cg_precond)
        if fp.cg_frozen_rows:
            print(f"  [cg] breakdown guard froze {fp.cg_frozen_rows} rows")
        t = fp.prune_time
        fp.free()
        return t

    _calibrate_and_prune(args, model, tokenizer, device, prune_n, prune_m, make, prune_one)


PRUNERS = {
    "magnitude": prune_magnitude,
    "wanda": prune_wanda,
    "sparsegpt": prune_sparsegpt,
    "factorprune": prune_factorprune,
}
