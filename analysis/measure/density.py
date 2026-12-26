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
criterion "retains >= 90% of val-loss quality"; the pass@1 form of their criterion needs
sampling and is not computed here. Also reported per sigma: mean, std (ddof 1), median,
min and max of delta, and every delta.

JSON keys (``KEYS``): definition, threshold, base_loss, n_draws, seed, sigmas, by_sigma
(a list; each item has ``SIGMA_KEYS``: sigma, density, mean_delta, std_delta,
median_delta, min_delta, max_delta, deltas), seconds.
"""
import math
import statistics
import time

from analysis.measure.common import DENSITY_THRESHOLD

KEYS = ("definition", "threshold", "base_loss", "n_draws", "seed", "sigmas", "by_sigma", "seconds")
SIGMA_KEYS = ("sigma", "density", "mean_delta", "std_delta", "median_delta", "min_delta", "max_delta", "deltas")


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


def solution_density(params, loss_fn, sigmas=(1e-3, 3e-3, 1e-2), n_draws=20, seed=0, threshold=DENSITY_THRESHOLD):
    """loss_fn() -> L at the current values of params. params are restored on exit."""
    import torch
    started = time.monotonic()
    base = [p.detach().clone() for p in params]
    base_loss = loss_fn()
    deltas = {s: [] for s in sigmas}
    gen = torch.Generator().manual_seed(seed)
    try:
        for _ in range(n_draws):
            direction = filter_normalized_direction(params, gen)
            for sigma in sigmas:
                with torch.no_grad():
                    for p, b, d in zip(params, base, direction):
                        p.copy_(b).add_(d, alpha=sigma)
                deltas[sigma].append(loss_fn() - base_loss)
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
    return {"definition": "fraction of filter-normalised Gaussian perturbations theta + sigma d whose "
                          "loss increase is <= threshold (ln(10/9): keeps >= 90% of exp(-L))",
            "threshold": threshold, "base_loss": base_loss, "n_draws": n_draws, "seed": seed,
            "sigmas": list(sigmas), "by_sigma": by_sigma, "seconds": time.monotonic() - started}
