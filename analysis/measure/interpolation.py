"""Loss along the straight line between two arms, and the distance between them (brief §8 "Geometry").

For a pair (X, B) (default A -> B and C -> B) and alpha in {0, 0.1, ..., 1} (11 points):

    theta(alpha) = (1 - alpha) * theta_X + alpha * theta_B

over every parameter in ``named_parameters`` (the tied embedding once; buffers such as
the rotary frequencies are identical in all arms and left alone). At each point the
loss of every requested loss set is computed (``common.py``: fp32, fixed batches; the
same batches as the curvature and density measures). alpha = 0 is X and alpha = 1 is B.

Reported per loss set: ``losses`` (one per alpha), ``endpoint_losses`` [L(0), L(1)],
``barrier`` = max_alpha [L(alpha) - ((1 - alpha) L(0) + alpha L(1))] (Frankle et al. 2020;
> 0 means a bump above the chord, i.e. not linearly connected) and the alpha where it is
attained, ``min_loss`` and ``argmin_alpha`` (is there a point on the segment below both
ends?). Per pair: ``distance_l2`` = ||theta_B - theta_X||_2 over all parameters,
``norm_from`` = ||theta_X||, ``norm_to`` = ||theta_B||, ``distance_rel`` =
distance_l2 / norm_from.

JSON keys (``KEYS``): definition, from, to, alphas, distance_l2, norm_from, norm_to,
distance_rel, by_loss_set (loss-set name -> ``SET_KEYS``: losses, endpoint_losses,
barrier, barrier_alpha, min_loss, argmin_alpha), seconds.
"""
import math
import time

KEYS = ("definition", "from", "to", "alphas", "distance_l2", "norm_from", "norm_to", "distance_rel",
        "by_loss_set", "seconds")
SET_KEYS = ("losses", "endpoint_losses", "barrier", "barrier_alpha", "min_loss", "argmin_alpha")


def alphas_for(points):
    return [round(i / (points - 1), 10) for i in range(points)]


def interpolate(model, state_from, state_to, loss_fns, points=11, names=("X", "B")):
    """state_*: {param name: CPU fp32 tensor}; loss_fns: {set name: callable() -> L at model's current weights}.

    The model's parameters are overwritten (left at theta_B at the end).
    """
    import torch
    started = time.monotonic()
    params = dict(model.named_parameters())
    if set(params) != set(state_from) or set(params) != set(state_to):
        raise SystemExit("Interpolation endpoints do not have the model's parameter names")
    sq = {"d": 0.0, "f": 0.0, "t": 0.0}
    for n in params:
        a, b = state_from[n].double(), state_to[n].double()
        if a.shape != b.shape:
            raise SystemExit(f"Interpolation endpoints differ in the shape of {n}")
        sq["d"] += float((b - a).pow(2).sum())
        sq["f"] += float(a.pow(2).sum())
        sq["t"] += float(b.pow(2).sum())
    alphas = alphas_for(points)
    losses = {name: [] for name in loss_fns}
    for alpha in alphas:
        with torch.no_grad():
            for n, p in params.items():
                a = state_from[n].to(device=p.device, dtype=torch.float32)
                b = state_to[n].to(device=p.device, dtype=torch.float32)
                p.copy_(torch.lerp(a, b, alpha) if 0.0 < alpha < 1.0 else (a if alpha == 0.0 else b))
        for name, fn in loss_fns.items():
            losses[name].append(fn())
    by_set = {}
    for name, ls in losses.items():
        gaps = [l - ((1 - al) * ls[0] + al * ls[-1]) for al, l in zip(alphas, ls)]
        top = max(range(len(gaps)), key=gaps.__getitem__)
        low = min(range(len(ls)), key=ls.__getitem__)
        by_set[name] = {"losses": ls, "endpoint_losses": [ls[0], ls[-1]], "barrier": gaps[top],
                        "barrier_alpha": alphas[top], "min_loss": ls[low], "argmin_alpha": alphas[low]}
    return {"definition": "L((1 - alpha) theta_from + alpha theta_to) on the fixed loss sets",
            "from": names[0], "to": names[1], "alphas": alphas, "distance_l2": math.sqrt(sq["d"]),
            "norm_from": math.sqrt(sq["f"]), "norm_to": math.sqrt(sq["t"]),
            "distance_rel": math.sqrt(sq["d"]) / math.sqrt(sq["f"]) if sq["f"] else math.nan,
            "by_loss_set": by_set, "seconds": time.monotonic() - started}
