"""Per-matrix singular-value spectra (brief §8 "Spectra": does cooldown concentrate weight in principal directions?).

Matrices: every 2-D parameter in ``named_parameters`` order, i.e. every linear weight
(q, k, v, o, gate, up, down per layer) and the token embedding (= the tied LM head,
listed once). Singular values sigma_1 >= ... >= sigma_r (r = min(rows, cols)) are
computed with ``torch.linalg.svdvals`` in float64 on the CPU (exact to float64 rounding,
the same on every machine). Per matrix:

- ``top_sv`` = sigma_1 (spectral norm); ``fro`` = ||W||_F = sqrt(sum sigma_i^2);
- ``stable_rank`` = sum sigma_i^2 / sigma_1^2 (Rudelson & Vershynin 2007);
- ``effective_rank`` = exp(-sum p_i ln p_i), p_i = sigma_i / sum_j sigma_j (Roy & Vetterli
  2007; zero singular values contribute 0);
- ``top1pct_energy`` = sum_{i <= k} sigma_i^2 / sum sigma_i^2 with k = max(1, ceil(r / 100))
  (the "top-1% singular directions" of brief §8 Stage 4);
- ``singular_values``: all of them, descending (omitted with keep_values=False).

``summary`` gives the mean over matrices of top_sv, stable_rank, effective_rank and
top1pct_energy, and the same means over the block matrices only (no embedding).

JSON keys (``KEYS``): definition, n_matrices, matrices (a list; each has ``MATRIX_KEYS``:
name, shape, top_sv, fro, stable_rank, effective_rank, top1pct_energy, and
singular_values when kept), summary, seconds.
"""
import math
import time

KEYS = ("definition", "n_matrices", "matrices", "summary", "seconds")
MATRIX_KEYS = ("name", "shape", "top_sv", "fro", "stable_rank", "effective_rank", "top1pct_energy")
STATS = ("top_sv", "stable_rank", "effective_rank", "top1pct_energy")


def matrix_stats(weight, keep_values=True):
    import torch
    s = torch.linalg.svdvals(weight.detach().to("cpu", torch.float64))
    energy = s.pow(2)
    total = float(energy.sum())
    top = float(s[0]) if s.numel() else 0.0
    p = s / s.sum() if float(s.sum()) > 0 else s
    entropy = float(-(p[p > 0] * p[p > 0].log()).sum())
    k = max(1, math.ceil(s.numel() / 100))
    out = {"shape": list(weight.shape), "top_sv": top, "fro": math.sqrt(total),
           "stable_rank": total / top ** 2 if top > 0 else 0.0, "effective_rank": math.exp(entropy) if total > 0 else 0.0,
           "top1pct_energy": float(energy[:k].sum()) / total if total > 0 else 0.0}
    if keep_values:
        out["singular_values"] = s.tolist()
    return out


def model_spectra(model, keep_values=True):
    started = time.monotonic()
    matrices = [{"name": name, **matrix_stats(p, keep_values)}
                for name, p in model.named_parameters() if p.dim() == 2]

    def means(items):
        return {k: sum(m[k] for m in items) / len(items) for k in STATS} if items else {}

    blocks = [m for m in matrices if ".layers." in m["name"]]
    return {"definition": "float64 svdvals of every 2-D weight; stable rank sum s^2 / s1^2; effective rank "
                          "exp(entropy of s / sum s); top1pct_energy = energy share of the top ceil(r/100) values",
            "n_matrices": len(matrices), "matrices": matrices,
            "summary": {"all": means(matrices), "blocks": means(blocks)}, "seconds": time.monotonic() - started}
