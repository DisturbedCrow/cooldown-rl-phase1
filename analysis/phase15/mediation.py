"""Dose mediation (PREREG A5.15, A9.3; the reviewer's point 2, "report it as mediation") on Phase 1's 18 seed-level
points: 6 dose conditions (C 0, E05, E10, E25, E50, B 1.0) x seeds 0-2, per RL LR (3e-5 and 1e-5).

    python -m analysis.phase15.mediation [--log]

Statistic: partial Spearman correlation of final pass@1 (step 300) with the cooldown fraction, given pre-RL pass@1
(step-0 eval of the same run), and again given pre-RL pass@64 (results/stage3/passk-colab, 512 problems x 64 samples).
Rank-transform, partial Pearson on the ranks, two-sided p from t with n - 3 df. The raw Spearman with dose is reported
beside it. Inputs: results/stage4/wave2_table.json (Phase 1's per-seed finals and step-0 pass@1).
Writes results/phase15/mediation/mediation.json and analysis/phase15/MEDIATION.md.
"""
import argparse
import json
import math
from pathlib import Path

from analysis.phase15 import decide

ROOT = Path(__file__).resolve().parents[2]
E_FRACTION = {"C": 0.0, "E05": 0.05, "E10": 0.10, "E25": 0.25, "E50": 0.50, "B": 1.0}
LRS = (3e-5, 1e-5)


def ranks(xs):
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    r = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2 + 1  # ties get the mean rank
        i = j + 1
    return r


def pearson(x, y):
    mx, my = sum(x) / len(x), sum(y) / len(y)
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))
    sxx, syy = sum((a - mx) ** 2 for a in x), sum((b - my) ** 2 for b in y)
    return sxy / math.sqrt(sxx * syy)


def betainc(a, b, x):
    """Regularized incomplete beta I_x(a, b) (continued fraction, Numerical Recipes betacf)."""
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    lbeta = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
    front = math.exp(lbeta + a * math.log(x) + b * math.log(1 - x))
    if x > (a + 1) / (a + b + 2):
        return 1.0 - betainc(b, a, 1 - x)
    c, d = 1.0, 1.0 - (a + b) * x / (a + 1)
    d = 1.0 / (d if abs(d) > 1e-300 else 1e-300)
    f = d
    for m in range(1, 300):
        for num in (m * (b - m) * x / ((a + 2 * m - 1) * (a + 2 * m)),
                    -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 2 * m + 1))):
            d = 1.0 + num * d
            d = 1.0 / (d if abs(d) > 1e-300 else 1e-300)
            c = 1.0 + num / c
            c = c if abs(c) > 1e-300 else 1e-300
            f *= c * d
        if abs(c * d - 1.0) < 1e-12:
            break
    return front * f / a


def t_two_sided_p(t, df):
    return betainc(df / 2, 0.5, df / (df + t * t))


def partial(x, y, z):
    rx, ry, rz = ranks(x), ranks(y), ranks(z)
    rxy, rxz, ryz = pearson(rx, ry), pearson(rx, rz), pearson(ry, rz)
    r = (rxy - rxz * ryz) / math.sqrt((1 - rxz ** 2) * (1 - ryz ** 2))
    df = len(x) - 3
    t = r * math.sqrt(df / (1 - r * r))
    return {"rho": r, "t": t, "df": df, "p": t_two_sided_p(t, df)}


def raw(x, y):
    r = pearson(ranks(x), ranks(y))
    df = len(x) - 2
    t = r * math.sqrt(df / (1 - r * r))
    return {"rho": r, "df": df, "p": t_two_sided_p(t, df)}


def pass64(seed, arm):
    f = ROOT / f"results/stage3/passk-colab/n-s{seed}-{arm}/calibration.json"
    if not f.exists():
        return None
    cells = [c for c in json.loads(f.read_text())["cells"] if c.get("problems")]
    n = sum(c["problems"] for c in cells)
    return sum(c["pass64"] * c["problems"] for c in cells) / n


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--log", action="store_true")
    args = p.parse_args(argv)
    arms = json.loads((ROOT / "results/stage4/wave2_table.json").read_text())["arms"]
    out = {}
    for lr in LRS:
        pts = []
        for arm, dose in E_FRACTION.items():
            e = arms.get(f"{arm}@{lr:.0e}")
            if e is None:
                continue
            for s in ("0", "1", "2"):
                fin, pre = e["final"].get(s), e["pre"].get(s)
                if fin is not None and pre is not None:
                    pts.append({"arm": arm, "seed": int(s), "dose": dose, "final": fin, "pre_pass1": pre,
                                "pre_pass64": pass64(int(s), arm)})
        x, y = [q["dose"] for q in pts], [q["final"] for q in pts]
        row = {"n": len(pts), "points": pts, "raw_spearman": raw(x, y),
               "partial_given_pass1": partial(x, y, [q["pre_pass1"] for q in pts])}
        if all(q["pre_pass64"] is not None for q in pts):
            row["partial_given_pass64"] = partial(x, y, [q["pre_pass64"] for q in pts])
        out[f"{lr:.0e}"] = row
    dest = ROOT / "results/phase15/mediation"
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "mediation.json").write_text(json.dumps(out, indent=1) + "\n")
    L = ["# Dose mediation on Phase 1's seed-level points (6 doses × 3 seeds)", "",
         "Partial Spearman of final pass@1 (step 300) with the cooldown fraction, given pre-RL pass@1 (step 0) or "
         "pre-RL pass@64. Source: `results/phase15/mediation/mediation.json` (`python -m analysis.phase15.mediation`).", "",
         "| RL LR | n | ρ(dose, final) | partial ρ given pass@1 | partial ρ given pass@64 |", "| --- | --- | --- | --- | --- |"]
    fmt = lambda d: f"{d['rho']:+.2f} (p = {d['p']:.2f})" if d else "—"
    for lr, r in out.items():
        L.append(f"| {lr} | {r['n']} | {fmt(r['raw_spearman'])} | {fmt(r['partial_given_pass1'])} | "
                 f"{fmt(r.get('partial_given_pass64'))} |")
    L += ["", "Reading: a partial ρ near 0 (large p) means the dose effect on final pass@1 is carried by where each model "
          "starts (mediated); a partial ρ that stays positive and small-p would mean dose matters beyond the head start."]
    (ROOT / "analysis/phase15/MEDIATION.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    if args.log:
        decide.log("Mediation (A5.15/A9.3)", {"points": "Phase 1, 6 doses x 3 seeds, per LR"},
                   {k: {q: v[q] for q in ("n", "raw_spearman", "partial_given_pass1", "partial_given_pass64") if q in v}
                    for k, v in out.items()}, ["results/stage4/wave2_table.json"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
