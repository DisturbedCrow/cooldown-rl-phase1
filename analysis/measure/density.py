"""Solution density: how much of a random neighbourhood of the weights keeps the loss.

Perturbation (filter-normalised Gaussian directions, Li et al. 2018, "Visualizing the
Loss Landscape of Neural Nets")
-------------------------------------------------------------------------------
For draw k (k = 0..19) a direction d_k has one entry per parameter, d ~ N(0, 1), then
each *filter* is rescaled to the norm of the same filter of the weights:

- 2-D tensors (every linear weight and the tied embedding) [out, in]: each row
  (an output unit; for the embedding, one token's vector) gets ||d_row|| = ||theta_row||;
- 1-D tensors (the RMSNorm gains): the whole vector gets ||d|| = ||theta||.

All weights are perturbed (brief §8 "to all weights"; Li et al. leave norm/bias
parameters out, we do not). The perturbed model is theta + sigma * d_k, so each filter
moves by exactly sigma times its own norm ("relative scale sigma"), for
sigma in {1e-3, 3e-3, 1e-2}. Directions come from one CPU ``torch.Generator`` seeded
with ``seed`` (default 0), drawn tensor by tensor in ``named_parameters`` order: draw k
is the same direction for every sigma and every arm (paired comparisons).

Density
-------
delta_k(sigma) = L(theta + sigma d_k) - L(theta), with L the fixed-set loss of
``common.py`` (fp32; default sets ``val_mix`` 8 x 16 x 1024 and ``tasks``).
density(sigma) = fraction of the 20 draws with delta_k(sigma) <= tau, where
tau = ln(10/9) = 0.10536 nats/token: the perturbed model keeps at least 90% of the clean
model's per-token "quality" exp(-L) (geometric-mean probability of the targets, i.e.
perplexity rises by at most 11.1%). This is the loss form of the Aleph Alpha 2026
criterion "retains >= 90% of val-loss quality". Also reported per sigma: mean, std (ddof 1), median,
min and max of delta, and every delta.

Second condition (D1 amendment, configs/stage3/MEASURE_AMENDMENTS.md): when ``task_fn`` is given (task pass@1 of
the current weights, ``taskacc.py``), each draw is also scored on the task set, and per sigma ``density_task`` =
fraction of draws with pass@1(theta + sigma d_k) >= ``task_retain`` (0.9) x pass@1(theta), and ``density_both`` =
fraction meeting **both** conditions: the spec §8 definition. ``density`` keeps its loss-only meaning, so files
written before the amendment stay comparable. The task evaluation uses no randomness (greedy), so adding it leaves
every direction and every loss delta unchanged.

JSON keys (``KEYS``): definition, threshold, base_loss, n_draws, seed, sigmas, by_sigma
(a list; each item has ``SIGMA_KEYS``: sigma, density, mean_delta, std_delta,
median_delta, min_delta, max_delta, deltas), seconds.
"""
import math
import statistics
import time

from analysis.measure.common import DENSITY_THRESHOLD

KEYS = ("definition", "threshold", "base_loss", "n_draws", "seed", "sigmas", "by_sigma", "seconds")
TASK_KEYS = ("task_retain", "base_pass1", "task")  # added when task_fn is given
SIGMA_KEYS = ("sigma", "density", "mean_delta", "std_delta", "median_delta", "min_delta", "max_delta", "deltas")
SIGMA_TASK_KEYS = ("density_task", "density_both", "pass1s", "mean_pass1")


def filter_normalized_direction(params, gen):
    import torch
    out = []
    for p in params:
        d = torch.randn(p.shape, generator=gen, dtype=torch.float32)
        w = p.detach().to("cpu", torch.float32)
        if p.dim() >= 2:
            d2, w2 = d.reshape(p.shape[0], -1), w.reshape(p.shape[0], -1)
            d = (d2 * (w2.norm(dim=1) / d2.norm(dim=1).clamp_min(1e-30))[:, None]).reshape(p.shape)
        else:
            d = d * (w.norm() / d.norm().clamp_min(1e-30))
        out.append(d.to(device=p.device, dtype=p.dtype))
    return out


def solution_density(params, loss_fn, sigmas=(1e-3, 3e-3, 1e-2), n_draws=20, seed=0, threshold=DENSITY_THRESHOLD,
                     task_fn=None, task_retain=0.9, task_info=None):
    """loss_fn() -> L at the current values of params; task_fn() -> task pass@1 (optional). params are restored."""
    import torch
    started = time.monotonic()
    base = [p.detach().clone() for p in params]
    base_loss = loss_fn()
    base_pass1 = task_fn() if task_fn else None
    deltas = {s: [] for s in sigmas}
    pass1s = {s: [] for s in sigmas}
    gen = torch.Generator().manual_seed(seed)
    try:
        for _ in range(n_draws):
            direction = filter_normalized_direction(params, gen)
            for sigma in sigmas:
                with torch.no_grad():
                    for p, b, d in zip(params, base, direction):
                        p.copy_(b).add_(d, alpha=sigma)
                deltas[sigma].append(loss_fn() - base_loss)
                if task_fn:
                    pass1s[sigma].append(task_fn())
            del direction
    finally:
        with torch.no_grad():
            for p, b in zip(params, base):
                p.copy_(b)
    by_sigma = []
    for sigma in sigmas:
        xs = deltas[sigma]
        by_sigma.append({"sigma": sigma, "density": sum(x <= threshold for x in xs) / len(xs),
                         "mean_delta": statistics.fmean(xs),
                         "std_delta": statistics.stdev(xs) if len(xs) > 1 else math.nan,
                         "median_delta": statistics.median(xs), "min_delta": min(xs), "max_delta": max(xs),
                         "deltas": xs})
        if task_fn:
            ps = pass1s[sigma]
            keep = [p >= task_retain * base_pass1 for p in ps]
            by_sigma[-1].update(density_task=sum(keep) / len(ps),
                                density_both=sum(k and x <= threshold for k, x in zip(keep, xs)) / len(ps),
                                pass1s=ps, mean_pass1=statistics.fmean(ps))
    out = {"definition": "fraction of filter-normalised Gaussian perturbations theta + sigma d whose "
                          "loss increase is <= threshold (ln(10/9): keeps >= 90% of exp(-L))",
            "threshold": threshold, "base_loss": base_loss, "n_draws": n_draws, "seed": seed,
            "sigmas": list(sigmas), "by_sigma": by_sigma, "seconds": None}
    if task_fn:
        out.update(task_retain=task_retain, base_pass1=base_pass1, task=task_info)
    out["seconds"] = time.monotonic() - started
    return out
