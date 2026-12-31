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


# Phase 1.6 (PREREG A38): transformers 5.x swaps hub kernels into a model loaded by ``from_pretrained`` unless
# USE_HUB_KERNELS is off; the hub SiLU kernel's backward has no autograd kernel, so double backprop through it returns
# zero and an HVP silently drops every path through an MLP activation (measured: v^T H v 76.0 against 861.8 by central
# differences on s15-D). Every process that imports this module loads models with hub kernels off.
import os as _os
_os.environ["USE_HUB_KERNELS"] = "0"


def assert_no_hub_kernels(model):
    """SystemExit if hub kernels were swapped into ``model`` (its HVPs would be wrong)."""
    if getattr(model, "use_kernels", False) or getattr(model, "_use_kernels", False):
        raise SystemExit("model has hub kernels swapped in (transformers use_kernels); its HVPs would be wrong")


def hvp_selfcheck(params, loss_terms, seed=123, eps=1e-4, rtol=0.01):
    """v^T H v by double backprop against the central difference v^T (g(θ+εv) - g(θ-εv)) / 2ε, on the first piece.

    First-order backprop only on the difference side, so a broken double backward shows as a mismatch. Parameters
    are restored exactly (added back from saved copies)."""
    import itertools
    import torch
    first = lambda: itertools.islice(loss_terms(), 1)  # noqa: E731
    gen = torch.Generator(device=params[0].device).manual_seed(seed)
    v = [torch.randn(p.shape, device=p.device, generator=gen, dtype=p.dtype) for p in params]
    t = time.time()
    vhv = sum((h.double() * x.double()).sum() for h, x in zip(hvp(params, first, v), v)).item()

    def grad():
        out = [torch.zeros_like(p) for p in params]
        for term in first():
            for o, g in zip(out, torch.autograd.grad(term, params, allow_unused=True)):
                if g is not None:
                    o += g
        return out
    saved = [p.detach().clone() for p in params]
    with torch.no_grad():
        for p, x in zip(params, v):
            p.add_(eps * x)
    gp = grad()
    with torch.no_grad():
        for p, x, s0 in zip(params, v, saved):
            p.copy_(s0).sub_(eps * x)
    gm = grad()
    with torch.no_grad():
        for p, s0 in zip(params, saved):
            p.copy_(s0)
    fd = sum(((a.double() - b.double()) * x.double()).sum() for a, b, x in zip(gp, gm, v)).item() / (2 * eps)
    rel = abs(vhv - fd) / max(abs(fd), 1e-12)
    return {"vHv": vhv, "fd": fd, "rel_err": rel, "eps": eps, "rtol": rtol, "ok": rel <= rtol,
            "seconds": time.time() - t}


def checked(model, params, loss_terms):
    """assert_no_hub_kernels + hvp_selfcheck; SystemExit on a failed check, else the check's record."""
    assert_no_hub_kernels(model)
    r = hvp_selfcheck(params, loss_terms)
    if not r["ok"]:
        raise SystemExit(f"HVP self-check failed: v^T H v {r['vHv']:.6g} vs central difference {r['fd']:.6g}")
    return r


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


# ---- Phase 1.6 (PREREG R10) -------------------------------------------------------------------------------------

def hutchinson_trace_adaptive(params, loss_terms, min_probes=64, max_probes=512, rel_se=0.03, seed=0, names=None):
    """R10: Rademacher probes (the same generator and order as ``hutchinson_trace``, so its first n probe values are
    those of a fixed n-probe run) until stderr / |mean| < ``rel_se`` with at least ``min_probes``, or ``max_probes``.
    Returns ``hutchinson_trace``'s keys plus ``stop`` ("converged" | "max_probes") and ``rel_stderr``."""
    import torch
    started = time.monotonic()
    gen = torch.Generator().manual_seed(seed)
    names = names or [f"param{i}" for i in range(len(params))]
    values, blocks = [], [0.0] * len(params)
    stop, rel = "max_probes", float("nan")
    while len(values) < max_probes:
        v = rademacher(params, gen)
        hv = hvp(params, loss_terms, v)
        per = [float((a * b).sum(dtype=torch.float64)) for a, b in zip(v, hv)]
        values.append(sum(per))
        blocks = [s + x for s, x in zip(blocks, per)]
        del v, hv
        n = len(values)
        if n >= max(min_probes, 2):
            mean = sum(values) / n
            sd = math.sqrt(sum((x - mean) ** 2 for x in values) / (n - 1))
            rel = (sd / math.sqrt(n)) / abs(mean) if mean else float("inf")
            if rel < rel_se:
                stop = "converged"
                break
    n = len(values)
    mean = sum(values) / n
    std = math.sqrt(sum((x - mean) ** 2 for x in values) / (n - 1)) if n > 1 else float("nan")
    n_params = sum(p.numel() for p in params)
    return {"definition": "Hutchinson tr(H), Rademacher probes until stderr/|mean| < rel_se (min, max probes; R10)",
            "estimate": mean, "std": std, "stderr": std / math.sqrt(n), "n_probes": n, "seed": seed, "probes": values,
            "n_params": n_params, "trace_per_param": mean / n_params,
            "block_traces": {nm: s / n for nm, s in zip(names, blocks)}, "seconds": time.monotonic() - started,
            "stop": stop, "rel_stderr": (std / math.sqrt(n)) / abs(mean) if mean else float("inf"),
            "min_probes": min_probes, "max_probes": max_probes, "rel_se_target": rel_se}


def directional_curvature(params, loss_terms, direction):
    """c(d) = d^T H d / ||d||^2 by one exact HVP (fp32), with ||d|| and ||H d|| (R10)."""
    import torch
    started = time.monotonic()
    norm2 = _dot(direction, direction)
    if norm2 == 0.0:
        raise ValueError("zero direction")
    hd = hvp(params, loss_terms, direction)
    quad = _dot(direction, hd)
    hd_norm = math.sqrt(sum(float(x.double().pow(2).sum()) for x in hd))
    del hd
    torch.cuda.empty_cache() if torch.cuda.is_available() else None
    return {"c": quad / norm2, "dHd": quad, "norm": math.sqrt(norm2), "Hd_norm": hd_norm,
            "seconds": time.monotonic() - started}


def cosine(a, b):
    na, nb = math.sqrt(_dot(a, a)), math.sqrt(_dot(b, b))
    return _dot(a, b) / (na * nb) if na and nb else float("nan")
