"""Output entropy and calibration (ECE) of next-token predictions on held-out task solutions.

Tokens
------
The first 2,000 examples of the held-out ``test`` split stream
``tasks.gen.stream(task_seed=0, "test")`` (default: all kinds, pretraining size
distribution; ``--task_sizes`` selects the frozen RL task config once Stage 4
calibration fixes it), each encoded as in pretraining (prompt + solution + EOS, no BOS;
``common.task_examples``) and teacher-forced on its reference solution. The scored
positions are the solution tokens: every token after the prompt ``Q: <question>\\nA:``
up to and including the final EOS (so the stop decision is scored too).

Definitions (pooled over all scored tokens of all examples; fp32 softmax at T = 1)
--------------------------------------------------------------------------------
p = softmax(logits) at the position before the scored token.

- ``mean_entropy``: mean over scored tokens of H(p) = -sum_v p_v ln p_v (nats).
  ``mean_entropy_per_example`` averages per-example means instead (each example weight 1).
- ``ece`` (Guo et al. 2017, top-1): confidence c = max_v p_v, correct = [argmax_v p_v ==
  reference token]; 15 equal-width bins B_m = ((m-1)/15, m/15]; ECE = sum_m (|B_m| / n) *
  |acc(B_m) - conf(B_m)|. ``bins`` holds count, accuracy and mean confidence per bin (a
  reliability diagram).
- ``accuracy`` (top-1), ``mean_confidence``, ``nll`` (mean -ln p of the reference token),
  ``eos`` (at the final position: mean p(EOS) and top-1 rate of EOS: the "failure to stop"
  signal of Aleph Alpha 2026), and ``by_kind`` (the same numbers per task kind).

Why teacher forcing: the scored tokens are the same for every arm and contain no
sampling noise, so differences between arms are differences of the models. The entropy
that bounds RL exploration (Cui et al. 2025) is that of the policy's own samples; the RL
loop logs it at step 0, and this measure is its deterministic counterpart.

JSON keys (``KEYS``): definition, n_examples, n_tokens, mean_entropy,
mean_entropy_per_example, ece, n_bins, accuracy, mean_confidence, nll, bins, eos,
by_kind, seconds. Each bin has ``BIN_KEYS``: lo, hi, count, accuracy, confidence.
"""
import time

from analysis.measure.common import batch_examples, forward_logits

KEYS = ("definition", "n_examples", "n_tokens", "mean_entropy", "mean_entropy_per_example", "ece", "n_bins",
        "accuracy", "mean_confidence", "nll", "bins", "eos", "by_kind", "seconds")
BIN_KEYS = ("lo", "hi", "count", "accuracy", "confidence")


def token_stats(logits, targets, chunk=2048):
    """Per scored token: entropy, confidence, correct, nll (numpy float64 / bool), from logits [n, V]."""
    import numpy as np
    import torch
    out = {"entropy": [], "confidence": [], "correct": [], "nll": []}
    for start in range(0, logits.shape[0], chunk):
        lg, tg = logits[start:start + chunk].float(), targets[start:start + chunk]
        logp = torch.log_softmax(lg, dim=-1)
        p = logp.exp()
        out["entropy"].append(torch.special.entr(p).sum(-1).double().cpu())
        conf, pred = p.max(-1)
        out["confidence"].append(conf.double().cpu())
        out["correct"].append((pred == tg).cpu())
        out["nll"].append((-logp.gather(-1, tg[:, None])[:, 0]).double().cpu())
        del logp, p
    return {k: torch.cat(v).numpy() if v else np.zeros(0) for k, v in out.items()}


def ece(confidence, correct, n_bins=15):
    """Top-1 expected calibration error with equal-width bins ((m-1)/M, m/M]; returns (ece, bins)."""
    import numpy as np
    conf = np.asarray(confidence, dtype=np.float64)
    hit = np.asarray(correct, dtype=np.float64)
    which = np.clip(np.ceil(conf * n_bins).astype(np.int64) - 1, 0, n_bins - 1)
    total, bins = 0.0, []
    for m in range(n_bins):
        mask = which == m
        count = int(mask.sum())
        acc = float(hit[mask].mean()) if count else None
        cf = float(conf[mask].mean()) if count else None
        if count:
            total += count / len(conf) * abs(acc - cf)
        bins.append({"lo": m / n_bins, "hi": (m + 1) / n_bins, "count": count, "accuracy": acc, "confidence": cf})
    return total, bins


def _summary(stats, n_bins):
    import numpy as np
    e, bins = ece(stats["confidence"], stats["correct"], n_bins)
    n = len(stats["entropy"])
    return {"n_tokens": n, "mean_entropy": float(np.mean(stats["entropy"])) if n else None, "ece": e,
            "accuracy": float(np.mean(stats["correct"])) if n else None,
            "mean_confidence": float(np.mean(stats["confidence"])) if n else None,
            "nll": float(np.mean(stats["nll"])) if n else None}, bins


def entropy_ece(model, examples, device, batch_size=16, n_bins=15, eos_id=0):
    import numpy as np
    import torch
    started = time.monotonic()
    pooled = {"entropy": [], "confidence": [], "correct": [], "nll": []}
    kinds, per_example, eos_prob, eos_top1 = [], [], [], []
    with torch.no_grad():
        for ids, targets, members in batch_examples(examples, batch_size, eos_id):
            logits = forward_logits(model, ids.to(device))
            mask = (targets != -100).to(device)
            stats = token_stats(logits[mask], targets.to(device)[mask])
            rows = mask.nonzero()[:, 0].cpu().numpy()
            for k in pooled:
                pooled[k].append(stats[k])
            kinds.extend(members[r]["kind"] for r in rows)
            for r, e in enumerate(members):
                sel = rows == r
                per_example.append(float(stats["entropy"][sel].mean()))
                last = np.flatnonzero(sel)[-1]  # the final target is EOS
                eos_prob.append(float(np.exp(-stats["nll"][last])))
                eos_top1.append(bool(stats["correct"][last]))
            del logits
    pooled = {k: np.concatenate(v) for k, v in pooled.items()}
    overall, bins = _summary(pooled, n_bins)
    kinds = np.array(kinds)
    by_kind = {}
    for kind in sorted(set(kinds.tolist())):
        sel = kinds == kind
        by_kind[kind], _ = _summary({k: v[sel] for k, v in pooled.items()}, n_bins)
    return {"definition": "teacher-forced held-out task solutions (incl. final EOS): mean next-token entropy (nats) "
                          "and top-1 ECE, 15 equal-width bins, pooled over scored tokens",
            "n_examples": len(examples), **overall, "mean_entropy_per_example": float(np.mean(per_example)),
            "n_bins": n_bins, "bins": bins,
            "eos": {"n": len(eos_prob), "mean_prob": float(np.mean(eos_prob)), "top1_rate": float(np.mean(eos_top1))},
            "by_kind": by_kind, "seconds": time.monotonic() - started}
