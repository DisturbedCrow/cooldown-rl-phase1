"""Dose mediation (PREREG A5.15, A9.3; the reviewer's point 2, "report it as mediation") on Phase 1's 18 seed-level
points: 6 dose conditions (C 0, E05, E10, E25, E50, B 1.0) x seeds 0-2, per RL LR (3e-5 and 1e-5).

    python -m analysis.phase15.mediation [--log] [--log36]

Statistic: partial Spearman correlation of final pass@1 (step 300) with the cooldown fraction, given pre-RL pass@1
(step-0 eval of the same run), and again given pre-RL pass@64 (results/stage3/passk-colab, 512 problems x 64 samples).
Rank-transform, partial Pearson on the ranks, two-sided p from t with n - 3 df. The raw Spearman with dose is reported
beside it. Inputs: results/stage4/wave2_table.json (Phase 1's per-seed finals and step-0 pass@1).
Writes results/phase15/mediation/mediation.json and analysis/phase15/MEDIATION.md.

A27 adds seeds 3-5 (W6, Azure T4s): the same 6 doses, RL 300 steps at both LRs, finals and step-0 pass@1 from
results/phase15/w6/rl-p15-w6-n-s<k>-<arm>-lr<lr>/eval.jsonl, so 6 doses x 6 seeds = 36 points per LR (A3.15's
design). The 36-point table is written as the runs land; --log36 logs it once, when all 36 points of both LRs are in.
"""
import argparse
import json
import math
from pathlib import Path

from analysis.phase15 import decide

ROOT = Path(__file__).resolve().parents[2]
E_FRACTION = {"C": 0.0, "E05": 0.05, "E10": 0.10, "E25": 0.25, "E50": 0.50, "B": 1.0}
LRS = (3e-5, 1e-5)
LR_NAME = {3e-5: "3e-5", 1e-5: "1e-5"}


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


def w6_points(lr):
    """Seeds 3-5 (A27): step-300 pass@1 and step-0 pass@1 of each W6 run at this LR, when its eval reached step 300."""
    pts = []
    for arm, dose in E_FRACTION.items():
        for s in (3, 4, 5):
            f = ROOT / f"results/phase15/w6/rl-p15-w6-n-s{s}-{arm}-lr{LR_NAME[lr]}/eval.jsonl"
            if not f.exists():
                continue
            ev = {}
            for line in f.read_text().splitlines():
                if line.strip():
                    r = json.loads(line)
                    ev[r["step"]] = r["pass1"]
            if 0 in ev and 300 in ev:
                pts.append({"arm": arm, "seed": s, "dose": dose, "final": ev[300], "pre_pass1": ev[0],
                            "pre_pass64": pass64(s, arm)})
    return pts


def stratified(pts, draws=10000, seed=4242):
    """A29.4: seed-stratified dose test. Residuals of final pass@1 on pre-RL pass@1 with seed fixed effects (OLS),
    Spearman of dose with the residuals; p from permuting dose within each seed (``draws`` draws, two-sided). Also the
    raw within-seed dose effect (final minus its seed mean). None when a seed has fewer than 3 points."""
    import random
    by = {}
    for q in pts:
        by.setdefault(q["seed"], []).append(q)
    if not by or min(len(v) for v in by.values()) < 3:
        return None
    # OLS with seed intercepts: demean final and pre within seed, slope from the pooled demeaned values
    dm = []
    for v in by.values():
        mf, mp = sum(q["final"] for q in v) / len(v), sum(q["pre_pass1"] for q in v) / len(v)
        dm += [(q, q["final"] - mf, q["pre_pass1"] - mp) for q in v]
    sxx = sum(x * x for _, _, x in dm)
    b = sum(y * x for _, y, x in dm) / sxx if sxx > 0 else 0.0
    order = [q for q, _, _ in dm]
    resid = [y - b * x for _, y, x in dm]
    raw = [y for _, y, _ in dm]
    dose = [q["dose"] for q in order]

    def rho(d, e):
        return pearson(ranks(d), ranks(e))
    obs_r, obs_raw = rho(dose, resid), rho(dose, raw)
    groups = {}
    for i, q in enumerate(order):
        groups.setdefault(q["seed"], []).append(i)
    rng = random.Random(seed)
    hit_r = hit_raw = 0
    for _ in range(draws):
        d = dose[:]
        for idx in groups.values():
            vals = [dose[i] for i in idx]
            rng.shuffle(vals)
            for i, v in zip(idx, vals):
                d[i] = v
        hit_r += abs(rho(d, resid)) >= abs(obs_r) - 1e-12
        hit_raw += abs(rho(d, raw)) >= abs(obs_raw) - 1e-12
    return {"n": len(pts), "seeds": len(by), "slope_on_pre_pass1": b,
            "rho_dose_resid": obs_r, "p_perm_resid": (hit_r + 1) / (draws + 1),
            "rho_dose_within_seed": obs_raw, "p_perm_within_seed": (hit_raw + 1) / (draws + 1), "draws": draws}


def stats(pts):
    x, y = [q["dose"] for q in pts], [q["final"] for q in pts]
    row = {"n": len(pts), "points": pts, "raw_spearman": raw(x, y),
           "partial_given_pass1": partial(x, y, [q["pre_pass1"] for q in pts])}
    if all(q["pre_pass64"] is not None for q in pts):
        row["partial_given_pass64"] = partial(x, y, [q["pre_pass64"] for q in pts])
    row["stratified"] = stratified(pts)
    return row


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--log", action="store_true")
    p.add_argument("--log36", action="store_true", help="log the 36-point result (A27); refused until it is complete")
    p.add_argument("--log_stratified", action="store_true", help="log A29.4's seed-stratified test on the 36 points")
    args = p.parse_args(argv)
    arms = json.loads((ROOT / "results/stage4/wave2_table.json").read_text())["arms"]
    out, out36 = {}, {}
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
        out[f"{lr:.0e}"] = stats(pts)
        out36[f"{lr:.0e}"] = stats(pts + w6_points(lr))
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
    complete = all(r["n"] == 36 and "partial_given_pass64" in r for r in out36.values())
    (dest / "mediation36.json").write_text(json.dumps({"complete": complete, **out36}, indent=1) + "\n")
    L += ["", "## With W6's seeds 3–5 (A27: 6 doses × 6 seeds)", "",
          ("All 36 points per LR are in." if complete else
           "Incomplete: the runs are still landing; this table is not the result until all 36 points per LR are in.") +
          " Seeds 3–5: W6's RL runs on Azure T4s (`results/phase15/w6/`), pre-RL pass@64 from the same calibration "
          "script. Source: `results/phase15/mediation/mediation36.json`.", "",
          "| RL LR | n | ρ(dose, final) | partial ρ given pass@1 | partial ρ given pass@64 |", "| --- | --- | --- | --- | --- |"]
    for lr, r in out36.items():
        L.append(f"| {lr} | {r['n']} | {fmt(r['raw_spearman'])} | {fmt(r['partial_given_pass1'])} | "
                 f"{fmt(r.get('partial_given_pass64'))} |")
    L += ["", "## Seed-stratified (A29.4: seed fixed effects, dose permuted within seed, 10,000 draws)", "",
          "| points | RL LR | n | ρ(dose, final − seed mean) | p | ρ(dose, residual given pre-RL pass@1) | p |",
          "| --- | --- | --- | --- | --- | --- | --- |"]
    for label, res in (("Phase 1 (seeds 0–2)", out), ("with seeds 3–5" + ("" if complete else " (incomplete)"), out36)):
        for lr, r in res.items():
            st = r.get("stratified")
            if st:
                L.append(f"| {label} | {lr} | {st['n']} | {st['rho_dose_within_seed']:+.2f} | {st['p_perm_within_seed']:.4f} | "
                         f"{st['rho_dose_resid']:+.2f} | {st['p_perm_resid']:.4f} |")
    L += ["", "Pre-RL pass@64 is ≥ 0.98 for every dose ≥ 5% (a ceiling), so the 'given pass@64' columns cannot absorb a "
          "dose effect; the stratified residual test (given pass@1) is the one to read (A29.4)."]
    L += ["", "Reading: a partial ρ near 0 (large p) means the dose effect on final pass@1 is carried by where each model "
          "starts (mediated); a partial ρ that stays positive and small-p would mean dose matters beyond the head start.",
          "The 36 points are 6 per seed, so they are not independent draws: the p-values treat them as if they were "
          "(as the 18-point ones do)."]
    (ROOT / "analysis/phase15/MEDIATION.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    if args.log:
        decide.log("Mediation (A5.15/A9.3)", {"points": "Phase 1, 6 doses x 3 seeds, per LR"},
                   {k: {q: v[q] for q in ("n", "raw_spearman", "partial_given_pass1", "partial_given_pass64") if q in v}
                    for k, v in out.items()}, ["results/stage4/wave2_table.json"])
    if args.log_stratified:
        if not complete:
            raise SystemExit("--log_stratified: not all 36 points per LR are in yet")
        decide.log("Mediation 36 seed-stratified (A29.4)", {"points": "6 doses x 6 seeds, seed fixed effects, dose permuted within seed"},
                   {k: v["stratified"] for k, v in out36.items()}, ["results/stage4/wave2_table.json", "results/phase15/w6"])
    if args.log36:
        if not complete:
            raise SystemExit("--log36: not all 36 points per LR are in yet")
        decide.log("Mediation 36 (A3.15/A27)", {"points": "6 doses x 6 seeds (Phase 1 seeds 0-2, W6 seeds 3-5), per LR"},
                   {k: {q: v[q] for q in ("n", "raw_spearman", "partial_given_pass1", "partial_given_pass64") if q in v}
                    for k, v in out36.items()}, ["results/stage4/wave2_table.json", "results/phase15/w6"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
