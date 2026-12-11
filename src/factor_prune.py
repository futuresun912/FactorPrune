"""
Factor-Prune: the per-layer solver.

Structured Hessians bridge metric-based and reconstruction-based one-shot LLM pruning.

We approximate the (damped) layer Hessian
        H = X X^T + lambda I            (X in R^{d_in x n}, n calibration tokens)
by a factor-analysis / diagonal-plus-low-rank surrogate
        H_hat = D + U U^T,              U in R^{d_in x k},  D diagonal,
where U spans the top-k (outlier) subspace of X X^T and
        D = diag(H) - diag(U U^T) = diag(H - U U^T)   (floored at eps).

Both one-shot-pruning ingredients then become closed-form through a single
k x k inverse via the Woodbury identity:

  * Selection:   keep-score  S_ij = |W_ij| * sqrt(alpha_j),  with the
    outlier-corrected channel importance  alpha_j = 1 / [H_hat^{-1}]_jj,
    where  [H_hat^{-1}]_jj = 1/D_jj - v_j^T M_k^{-1} v_j,  V = D^{-1} U,
    M_k = I_k + U^T D^{-1} U.

  * Reconstruction (fully batched, row-decoupled):
        R = (W .* (1 - M)) U                          (d_out x k)
        Z = R M_k^{-1}            [FAST, shared inverse]
            or per-row solve      [EXACT, M_k^{(i)} uses kept channels only]
        W_hat = M .* ( W + (Z U^T) / d )              (M in {0,1} keep-mask)

  * Optional refinement (FAST+CG): a few conjugate-gradient steps on the masked
    OBS system under the TRUE damped Gram H, warm-started from the FAST solution
    and preconditioned by the surrogate inverse (D + U U^T)^{-1} restricted to the
    kept support (Woodbury, O(d_out d_in k) per step). The mask is unchanged.

At k = 0 (and lambda = 0) the score is Wanda's (diagonal metric, no weight
update; with the default lambda = 0.01 it differs slightly, e.g. LLaMA-2-7B 2:4
PPL 12.22 vs 12.13); at full rank U U^T = X X^T the objective is the layer-wise
OBS / SparseGPT objective. k is a single knob that interpolates between the two.

This file is the minimal reference implementation of the core method. The
per-layer API mirrors the SparseGPT wrapper: construct with the layer, feed
calibration activations through ``add_batch`` (registered as a forward hook),
then call ``prune``.
"""

import math
import time

import torch
import torch.nn as nn
import transformers


def randomized_eigsh_psd(G, k, n_oversample=10, n_iter=4, generator=None):
    """Top-k eigenpairs of a symmetric PSD matrix G via randomized range finding.

    Implements the randomized SVD / range-finder of Halko, Martinsson & Tropp
    (2011) specialized to a symmetric PSD Gram matrix. Returns eigenvalues
    (descending) and eigenvectors, both restricted to the top-k.

    Args:
        G: (d, d) symmetric PSD matrix (float32 recommended).
        k: number of eigenpairs to return.
        n_oversample: oversampling p; the sketch has rank k + p.
        n_iter: number of subspace (power) iterations for accuracy.

    Returns:
        eigvals: (k,) tensor, descending.
        eigvecs: (d, k) tensor with orthonormal columns.
    """
    d = G.shape[0]
    k = int(min(k, d))
    if k <= 0:
        return (G.new_zeros(0), G.new_zeros(d, 0))
    ell = min(d, k + n_oversample)

    Omega = torch.randn(d, ell, device=G.device, dtype=G.dtype, generator=generator)
    Y = G @ Omega
    Q, _ = torch.linalg.qr(Y)
    # Subspace iteration: each step applies G once and re-orthonormalizes.
    for _ in range(n_iter):
        Y = G @ Q
        Q, _ = torch.linalg.qr(Y)

    # Rayleigh-Ritz: project G onto the range of Q and solve the small (ell x ell)
    # problem. Solve in float64 with a jitter fallback -- a low-precision Gram from
    # an ill-conditioned layer can make a low-precision eigh diverge.
    B = Q.T @ (G @ Q)
    B = (0.5 * (B + B.T)).double()
    try:
        evals, evecs = torch.linalg.eigh(B)      # ascending
    except torch._C._LinAlgError:
        jit = 1e-6 * B.diagonal().abs().mean().clamp_min(1e-12)
        evals, evecs = torch.linalg.eigh(B + jit * torch.eye(B.shape[0], device=B.device, dtype=B.dtype))
    evals = torch.flip(evals, dims=[0]).to(G.dtype)
    evecs = torch.flip(evecs, dims=[1]).to(G.dtype)
    eigvals = evals[:k].clamp_min(0.0)
    eigvecs = (Q @ evecs[:, :k])
    return eigvals, eigvecs


class FactorPrune:
    """Per-linear-layer Factor-Prune solver.

    Usage:
        fp = FactorPrune(linear, rank=128)
        handle = linear.register_forward_hook(lambda _, inp, out: fp.add_batch(inp[0].data, out.data))
        # ... run calibration data through the parent module ...
        handle.remove()
        fp.prune(sparsity=0.5, prune_n=2, prune_m=4, rank=128, mode="fast")
    """

    def __init__(self, layer, rank=0, gram_tf32=True):
        self.layer = layer
        self.dev = self.layer.weight.device
        W = layer.weight.data
        if isinstance(self.layer, nn.Conv2d):
            W = W.flatten(1)
        if isinstance(self.layer, transformers.Conv1D):
            W = W.t()
        self.rows = W.shape[0]          # d_out
        self.columns = W.shape[1]       # d_in
        self.nsamples = 0
        self.gram_tf32 = gram_tf32      # TF32 tensor-core Gram accumulation (faster, ~fp32 accuracy)
        # Accumulate the (2/n-scaled) input Gram X X^T in float32.
        self.H = torch.zeros((self.columns, self.columns), device=self.dev, dtype=torch.float32)

    def _prep_inp(self, inp):
        """Reshape a hook input to (d_in, n_tokens)."""
        if len(inp.shape) == 2:
            inp = inp.unsqueeze(0)
        if isinstance(self.layer, nn.Linear) or isinstance(self.layer, transformers.Conv1D):
            if len(inp.shape) == 3:
                inp = inp.reshape((-1, inp.shape[-1]))
            inp = inp.t()                       # (d_in, n_tokens_in_batch)
        return inp

    def add_batch(self, inp, out):
        inp = self._prep_inp(inp)
        # Running average of X X^T.
        n_new = inp.shape[1]
        self.H *= self.nsamples / (self.nsamples + n_new)
        self.nsamples += n_new
        inp = math.sqrt(2 / self.nsamples) * inp.float()
        prev_tf32 = torch.backends.cuda.matmul.allow_tf32
        if self.gram_tf32:
            # TF32 tensor cores: fp32 output + fp32 accumulate (~10-bit mantissa),
            # ~40x more accurate than a bf16-output matmul and ~2.7x faster than
            # true fp32. This is the default used for the paper's numbers.
            torch.backends.cuda.matmul.allow_tf32 = True
        else:
            torch.backends.cuda.matmul.allow_tf32 = False    # true fp32 (exact)
        self.H += inp.matmul(inp.t())
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32

    @torch.no_grad()
    def prune(self, sparsity, prune_n=0, prune_m=0, rank=32, percdamp=0.01,
              eps_floor=1e-8, mode="fast", n_oversample=10, n_iter=4, seed=0,
              cg_steps=0, cg_precond="lowrank"):
        """Run Factor-Prune on this layer and write the pruned weights back.

        Args:
            sparsity: target unstructured sparsity in [0, 1) (ignored for N:M).
            prune_n, prune_m: N:M semi-structured sparsity (0 disables -> unstructured).
            rank: low-rank factor width k. k=0 gives Wanda's score (exactly at percdamp=0).
            percdamp: ridge lambda as a fraction of the mean Gram diagonal.
            eps_floor: positive floor on the factor-analysis diagonal D.
            mode: "fast" (shared k x k inverse) or "exact" (per-row inverse).
            n_oversample, n_iter: randomized-eigsh parameters.
            seed: RNG seed for the randomized range finder (reproducibility).
            cg_steps: if > 0, refine the reconstruction with this many CG steps
                on the true damped Gram (FAST+CG; the paper uses 10). 0 = off.
            cg_precond: "lowrank" (surrogate inverse, used in the paper) or "jacobi".
        """
        cdtype = self.H.dtype
        W = self.layer.weight.data.clone()
        if isinstance(self.layer, nn.Conv2d):
            W = W.flatten(1)
        if isinstance(self.layer, transformers.Conv1D):
            W = W.t()
        W = W.to(cdtype)                # compute dtype (float32 in practice)

        tick = time.time()
        H = self.H
        dev = W.device
        d_in = self.columns
        k_req = int(min(rank, d_in))
        k = k_req

        # ---- diagonal of the Gram + dead-channel detection ----
        diagG = torch.diag(H).clone()
        dead = diagG == 0
        if dead.any():
            W[:, dead] = 0

        # ---- Damped Hessian diagonal:  diag(H) = diag(X X^T) + lambda ----
        lam = percdamp * diagG[~dead].mean() if (~dead).any() else percdamp * diagG.mean()
        lam = float(lam.clamp_min(1e-12)) if torch.is_tensor(lam) else max(float(lam), 1e-12)
        diagH = diagG + lam                              # (d_in,)

        # ---- Low-rank factor U (d_in x k):  U = Q * sqrt(evals) ----
        gen = torch.Generator(device=dev)
        gen.manual_seed(seed)
        if k_req > 0:
            evals, Q = randomized_eigsh_psd(H, k_req, n_oversample, n_iter, gen)
            k = int(min(k_req, evals.numel()))
            evals, Q = evals[:k], Q[:, :k]
            U = Q * evals.clamp_min(0.0).sqrt().unsqueeze(0)         # (d_in, k)
        else:
            k = 0
            U = torch.zeros(d_in, 0, device=dev, dtype=cdtype)

        # ---- Factor-analysis diagonal:  D = diag(H) - diag(U U^T), floored ----
        if k > 0:
            diagUU = (U * U).sum(dim=1)                  # (d_in,)
        else:
            diagUU = torch.zeros(d_in, device=dev, dtype=cdtype)
        D = (diagH - diagUU).clamp_min(eps_floor)        # (d_in,)
        Dinv = 1.0 / D

        # ---- Woodbury pieces:  V = D^{-1} U,  M_k = I + U^T D^{-1} U ----
        if k > 0:
            V = U * Dinv.unsqueeze(1)                    # (d_in, k)
            Mk = torch.eye(k, device=dev, dtype=cdtype) + U.T @ V   # (k, k)
            Mk = 0.5 * (Mk + Mk.T)
            try:
                Lk = torch.linalg.cholesky(Mk)
            except Exception:                            # ill-conditioned -> jitter
                jit = 1e-6 * torch.diag(Mk).mean()
                Lk = torch.linalg.cholesky(Mk + jit * torch.eye(k, device=dev, dtype=cdtype))
            # [H_hat^{-1}]_jj = 1/D_jj - v_j^T M_k^{-1} v_j
            #                 = 1/D_jj - || L^{-1} v_j ||^2   (triangular solve per row)
            sol = torch.linalg.solve_triangular(Lk, V.T, upper=False)  # (k, d_in)
            quad = (sol * sol).sum(dim=0)               # (d_in,)
            Hinv_diag = (Dinv - quad).clamp_min(1e-30)
        else:
            Mk = None
            Lk = None
            Hinv_diag = Dinv

        # ---- Outlier-corrected channel importance:  alpha_j = 1/[H_hat^{-1}]_jj ----
        alpha = 1.0 / Hinv_diag                          # (d_in,)
        sqrt_alpha = alpha.clamp_min(0.0).sqrt()

        # ---- Selection: keep-mask from the marginal score S_ij = |W_ij| sqrt(alpha_j) ----
        keep_mask = self._select_keep_mask(W.abs() * sqrt_alpha.unsqueeze(0),
                                           sparsity, prune_n, prune_m)

        # ---- Reconstruction (OBS compensation from the ORIGINAL W) ----
        self.cg_iters, self.cg_frozen_rows = 0, 0
        if cg_steps > 0:
            Hd = H.clone()
            Hd.diagonal().add_(lam)                      # damped TRUE Gram, H + lambda I
            W_full = self._cg_reconstruct(W, keep_mask, Hd, cg_steps,
                                          U if k > 0 else None, Dinv, Lk, cg_precond)
            del Hd
        elif k == 0:
            W_full = W.clone()                           # Wanda: no weight update
        else:
            Wp = W * (~keep_mask).to(W.dtype)
            R = Wp @ U
            if mode == "exact":
                Z = self._exact_solve(R, U, Dinv, keep_mask)
            else:
                Z = torch.cholesky_solve(R.T, Lk).T
            W_full = W + (Z @ U.T) * Dinv.unsqueeze(0)
        W_new = W_full * keep_mask.to(W_full.dtype)

        torch.cuda.synchronize() if dev.type == "cuda" else None
        self.prune_time = time.time() - tick

        # Expose the built factors for inspection / unit tests.
        self.D, self.U, self.alpha = D, U, alpha
        self.keep_mask = keep_mask
        self.r_used = k

        if isinstance(self.layer, transformers.Conv1D):
            W_new = W_new.t()
        self.layer.weight.data = W_new.reshape(self.layer.weight.shape).to(
            self.layer.weight.data.dtype)

    def _cg_reconstruct(self, W, keep_mask, Hd, n_cg, U, Dinv, Lk, precond="lowrank"):
        """FAST+CG: solve the masked OBS system row by row under the true Gram,
            (Hd)_{K_i,K_i} delta_i = (Hd)_{K_i,P_i} w_{i,P_i}     (K kept, P pruned),
        by batched preconditioned CG (all rows in parallel, no sequential sweep),
        warm-started from the closed-form FAST solution. Fixed step count, no
        early stop. Returns the unmasked weights (pruned entries keep W).
        """
        keep = keep_mask.to(W.dtype)
        Wp = W * (1.0 - keep)
        if U is not None and U.shape[1] > 0:             # warm start = FAST delta on the kept support
            Z = torch.cholesky_solve((Wp @ U).T, Lk).T
            x = ((Z @ U.T) * Dinv.unsqueeze(0)) * keep
        else:
            x = torch.zeros_like(W)
        if precond == "lowrank" and U is not None and U.shape[1] > 0:
            # K (D + U U^T)^{-1} K via Woodbury
            V = U * Dinv.unsqueeze(1)

            def apply_prec(r):
                t = torch.cholesky_solve((r @ V).T, Lk).T
                return (r * Dinv.unsqueeze(0) - t @ V.T) * keep
        else:
            Minv = (1.0 / torch.diag(Hd)).unsqueeze(0)    # Jacobi

            def apply_prec(r):
                return r * Minv * keep
        r = ((Wp - x) @ Hd) * keep                       # residual of the kept-support system
        z = apply_prec(r)
        p = z.clone()
        rz = (r * z).sum(dim=1, keepdim=True)
        # Breakdown guard: with a TF32 Gram the preconditioned system can become
        # numerically indefinite for a few rows (r.z or p.Ap <= 0). Such rows are
        # frozen at their last valid iterate instead of taking a huge step.
        active = torch.ones_like(rz, dtype=torch.bool)
        for _ in range(n_cg):
            Ap = (p @ Hd) * keep
            pAp = (p * Ap).sum(dim=1, keepdim=True)
            active = active & (pAp > 0) & (rz > 0)
            a = rz / pAp.clamp_min(1e-30)
            x = torch.where(active, x + a * p, x)
            r = torch.where(active, r - a * Ap, r)
            self.cg_iters += 1
            z = apply_prec(r)
            rz_new = (r * z).sum(dim=1, keepdim=True)
            p = z + (rz_new / rz.clamp_min(1e-30)) * p
            rz = rz_new
        self.cg_frozen_rows = int((~active).sum())
        return W + x * keep

    def _exact_solve(self, R, U, Dinv, keep_mask):
        """EXACT mode: per-row k x k solve with M_k^{(i)} using kept channels.

        M_k^{(i)} = I_k + sum_{j in kept(i)} D_jj^{-1} u_j u_j^T.
        Computed for all rows as a single batched GEMM + batched Cholesky solve.

        The per-row middle matrices use only the kept channels and can be far
        more ill-conditioned than FAST's shared matrix, so the k x k batched
        solve is done in float64 (float32 Cholesky degrades badly at scale and
        can make EXACT worse than FAST).
        """
        d_in, k = U.shape
        dev = U.device
        out_dtype = U.dtype
        U = U.double(); Dinv = Dinv.double(); R = R.double()
        keep_f = keep_mask.to(torch.float64)             # (d_out, d_in)
        outer = (U.unsqueeze(2) * U.unsqueeze(1)) * Dinv.view(-1, 1, 1)   # (d_in,k,k)
        outer = outer.reshape(d_in, k * k)
        Mk_all = (keep_f @ outer).reshape(-1, k, k)       # sum over kept channels
        Mk_all = Mk_all + torch.eye(k, device=dev, dtype=torch.float64).unsqueeze(0)
        Mk_all = 0.5 * (Mk_all + Mk_all.transpose(1, 2))
        L = torch.linalg.cholesky(Mk_all)                # (d_out, k, k)
        Z = torch.cholesky_solve(R.unsqueeze(2), L).squeeze(2)   # (d_out, k)
        return Z.to(out_dtype)

    @staticmethod
    def _select_keep_mask(W_metric, sparsity, prune_n, prune_m):
        """Build the keep-mask (True=keep) from a per-element keep-score.

        Unstructured: keep the top (1 - sparsity) fraction of each row.
        N:M: within each contiguous group of M input channels, keep the N with
        the largest score (marginal per-weight proxy).
        """
        d_in = W_metric.shape[1]
        keep_mask = torch.ones_like(W_metric, dtype=torch.bool)
        if prune_n != 0:
            for col in range(0, d_in, prune_m):
                grp = W_metric[:, col:col + prune_m]
                drop = torch.topk(grp, prune_m - prune_n, dim=1, largest=False)[1]
                keep_mask[:, col:col + prune_m].scatter_(1, drop, False)
        else:
            n_prune = int(round(d_in * sparsity))
            if n_prune > 0:
                drop = torch.topk(W_metric, n_prune, dim=1, largest=False)[1]
                keep_mask.scatter_(1, drop, False)
        return keep_mask

    def free(self):
        self.H = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
