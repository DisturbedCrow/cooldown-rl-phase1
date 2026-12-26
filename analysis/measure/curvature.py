"""Hessian trace (Hutchinson) and top Hessian eigenvalue (power iteration) of a fixed loss.

Objective and parameters
------------------------
H is the Hessian of L(theta) (``common.py``: token-weighted mean next-token CE over a
fixed loss set, fp32, math SDPA) with respect to every trainable parameter of the
model (all ``named_parameters``; the tied embedding / LM head counted once), at the
checkpoint's weights. Default loss sets: ``val_mix`` 8 batches x 16 rows x 1024 tokens
(N = 130,944 targets, seed 4242) and ``tasks`` (512 held-out task solutions).

Hessian-vector products
-----------------------
Exact HVPs by double backprop (Pearlmutter 1994): for each micro-batch piece
``l_j = sum_CE(micro-batch j) / N`` (sum_j l_j = L), ``g_j = d l_j / d theta`` with
``create_graph=True``, then ``(H v)_j = d (g_j . v) / d theta``; ``H v = sum_j (H v)_j``.
No finite differences, no autocast; fp32 throughout.

Hutchinson trace (Hutchinson 1989; as in PyHessian, Yao et al. 2020)
--------------------------------------------------------------------
``tr(H) ~= (1/m) sum_{i=1..m} v_i^T H v_i`` with m = 20 Rademacher probes (entries +-1
with probability 1/2). Probes come from one CPU ``torch.Generator`` seeded with
``seed`` (default 0), drawn tensor by tensor in ``named_parameters`` order, so every
arm (same shapes) gets the same 20 probes. Reported: ``estimate`` (the mean), ``std``
of the per-probe values (ddof 1), ``stderr`` = std / sqrt(m), every probe value, the
per-parameter-tensor block traces (mean over probes of v_p . (H v)_p, an unbiased
estimate of the trace of that tensor's diagonal block), and ``estimate / n_params``.

Top eigenvalue (power iteration)
--------------------------------
v_0 ~ N(0, I) from a CPU generator seeded with ``seed``, normalised; for k = 1..20:
w = H v_{k-1}, lambda_k = v_{k-1}^T w (Rayleigh quotient), r_k = ||w - lambda_k v_{k-1}|| / |lambda_k|,
v_k = w / ||w||. ``estimate`` = lambda_20. Power iteration converges to the eigenvalue
of largest *magnitude*; at a non-minimum that can be negative, so the sign is kept.
``rel_change_last`` = |lambda_20 - lambda_19| / |lambda_20| and ``residual_last`` = r_20 are
the convergence diagnostics (20 iterations do not guarantee convergence; read them).

JSON keys
---------
Hutchinson (``TRACE_KEYS``): definition, estimate, std, stderr, n_probes, seed, probes,
n_params, trace_per_param, block_traces, seconds.
Power iteration (``EIG_KEYS``): definition, estimate, n_iters, seed, rayleigh, residuals,
rel_change_last, residual_last, seconds.
"""
import math
import time

TRACE_KEYS = ("definition", "estimate", "std", "stderr", "n_probes", "seed", "probes", "n_params",
              "trace_per_param", "block_traces", "seconds")
EIG_KEYS = ("definition", "estimate", "n_iters", "seed", "rayleigh", "residuals", "rel_change_last",
            "residual_last", "seconds")


def hvp(params, loss_terms, vec):
    """H v for the loss sum(loss_terms()), accumulated piece by piece (exact)."""
    import torch
    out = [torch.zeros_like(p) for p in params]
    for term in loss_terms():
        grads = torch.autograd.grad(term, params, create_graph=True, allow_unused=True)
        pairs = [(g, v) for g, v in zip(grads, vec) if g is not None]
        dot = sum((g * v).sum() for g, v in pairs)
        if not getattr(dot, "requires_grad", False):  # loss linear in theta for this piece
            continue
        hv = torch.autograd.grad(dot, params, allow_unused=True)
        for o, h in zip(out, hv):
            if h is not None:
                o.add_(h.detach())
        del grads, pairs, dot, hv
    return out


def _dot(a, b):
    import torch
    return sum(float((x * y).sum(dtype=torch.float64)) for x, y in zip(a, b))


def rademacher(params, gen):
    import torch
    return [(torch.randint(0, 2, p.shape, generator=gen, dtype=torch.int8).to(torch.float32) * 2 - 1)
            .to(device=p.device, dtype=p.dtype) for p in params]


def hutchinson_trace(params, loss_terms, n_probes=20, seed=0, names=None):
    import torch
    started = time.monotonic()
    gen = torch.Generator().manual_seed(seed)
    names = names or [f"param{i}" for i in range(len(params))]
    values, blocks = [], [0.0] * len(params)
    for _ in range(n_probes):
        v = rademacher(params, gen)
        hv = hvp(params, loss_terms, v)
        per = [float((a * b).sum(dtype=torch.float64)) for a, b in zip(v, hv)]
        values.append(sum(per))
        blocks = [s + x for s, x in zip(blocks, per)]
        del v, hv
    mean = sum(values) / n_probes
    std = math.sqrt(sum((x - mean) ** 2 for x in values) / (n_probes - 1)) if n_probes > 1 else float("nan")
    n_params = sum(p.numel() for p in params)
    return {"definition": "Hutchinson tr(H) = mean_i v_i^T H v_i, Rademacher v_i, exact double-backprop HVPs",
            "estimate": mean, "std": std, "stderr": std / math.sqrt(n_probes), "n_probes": n_probes,
            "seed": seed, "probes": values, "n_params": n_params, "trace_per_param": mean / n_params,
            "block_traces": {n: s / n_probes for n, s in zip(names, blocks)},
            "seconds": time.monotonic() - started}


def top_eigenvalue(params, loss_terms, n_iters=20, seed=0):
    import torch
    started = time.monotonic()
    gen = torch.Generator().manual_seed(seed)
    v = [torch.randn(p.shape, generator=gen, dtype=torch.float32).to(device=p.device, dtype=p.dtype) for p in params]
    norm = math.sqrt(_dot(v, v))
    v = [x / norm for x in v]
    rayleigh, residuals = [], []
    for _ in range(n_iters):
        w = hvp(params, loss_terms, v)
        lam = _dot(v, w)
        res = math.sqrt(sum(float((x - lam * y).pow(2).sum(dtype=torch.float64)) for x, y in zip(w, v)))
        rayleigh.append(lam)
        residuals.append(res / abs(lam) if lam else float("inf"))
        norm = math.sqrt(_dot(w, w))
        if norm == 0.0:
            break
        v = [x / norm for x in w]
        del w
    last = rayleigh[-1]
    change = abs(last - rayleigh[-2]) / abs(last) if len(rayleigh) > 1 and last else float("nan")
    return {"definition": "power iteration on exact HVPs; estimate = last Rayleigh quotient v^T H v, ||v|| = 1",
            "estimate": last, "n_iters": n_iters, "seed": seed, "rayleigh": rayleigh, "residuals": residuals,
            "rel_change_last": change, "residual_last": residuals[-1], "seconds": time.monotonic() - started}
