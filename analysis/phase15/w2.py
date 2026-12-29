"""W2 tables, rule R8 (SFT LR per arm) and gate G3 (PREREG R8, G3; operational definitions A3.9, A3.17).

    python -m analysis.phase15.w2 [--w2 results/phase15/w2] [--log]

Reads every W2 run (``p15-w2-n-s<seed>-<arm>-lr<lr>/run/eval.jsonl``: pass1 and the loss sets every 25 steps,
exact KL(pi || pi_0) and the update norm) and writes ``results/phase15/w2/w2_table.json`` and ``analysis/phase15/W2.md``.
- **R8**: per arm, the LR with the highest seed-mean pass1 at step 300 (any margin); 1e-4 winning adds 3e-4 once; a
  win at 1e-5 is the lower edge (nothing added).
- **G3** (A3.9): per seed, a* = min(B's, C's step-300 pass1 at their R8 LRs); an arm's forgetting = Delta val_fwe
  (loss at the step minus loss at step 0) linearly interpolated at the point where pass1 first reaches a* (0 if it
  starts >= a*); gain = pass1(300) - pass1(0) at the R8 LR. Pass iff mean(forget_B - forget_C) > 2 x the sd of the
  per-seed differences AND the gain difference gain_B - gain_C has mean <= 0 or a 95% paired t-CI containing 0.
  Secondary: the same at matched steps (step 300).
"""
import argparse
import json
from pathlib import Path
import re
import statistics

from analysis.phase15 import decide as D

ROOT = Path(__file__).resolve().parents[2]
NAME = re.compile(r"p15-w2-n-s(\d)-([A-Z]\w*)-lr([0-9.e-]+)$")
LRS = (1e-5, 3e-5, 1e-4, 3e-4)


def runs(w2):
    out = {}
    for d in sorted(Path(w2).glob("p15-w2-n-s*")):
        m = NAME.match(d.name)
        ev = d / "run/eval.jsonl"
        if not m or not ev.exists() or (d / "DONE").read_text().strip() != "0":
            continue
        rows = D.read_jsonl(ev)
        if not rows or rows[-1]["step"] != 300:
            continue
        out[(m.group(2), float(m.group(3)), int(m.group(1)))] = rows
    return out


def at_step(rows, step, key):
    return next(r[key] for r in rows if r["step"] == step)


def forget_at(rows, target):
    """Delta val_fwe where pass1 first reaches ``target`` (linear between eval points); 0 if pass1(0) >= target."""
    base = rows[0]["loss_val_fwe"]
    if rows[0]["pass1"] >= target:
        return 0.0
    for a, b in zip(rows, rows[1:]):
        if b["pass1"] >= target:
            f = (target - a["pass1"]) / (b["pass1"] - a["pass1"]) if b["pass1"] != a["pass1"] else 1.0
            return (a["loss_val_fwe"] + f * (b["loss_val_fwe"] - a["loss_val_fwe"])) - base
    return None  # never reached: the arm is reported, G3 cannot use the seed


def mean_sd(xs):
    xs = [x for x in xs if x is not None]
    return (statistics.mean(xs) if xs else None, statistics.stdev(xs) if len(xs) > 1 else None, len(xs))


def r8(table):
    picks = {}
    for arm in sorted({k[0] for k in table}):
        means = {lr: statistics.mean(at_step(table[(arm, lr, s)], 300, "pass1") for s in range(3))
                 for lr in LRS if all((arm, lr, s) in table for s in range(3))}
        best = max(means, key=means.get)
        note = ("1e-4 wins: 3e-4 is added once" if best == 1e-4 and 3e-4 not in means else
                "upper edge (3e-4 wins after the one extension; nothing more added)" if best == 3e-4 else
                "lower edge (1e-5 wins; nothing added)" if best == 1e-5 else "interior")
        picks[arm] = {"lr": best, "seed_mean_pass1_300": means, "note": note}
    return picks


def g3(table, picks):
    per_seed = []
    for s in range(3):
        b, c = table[("B", picks["B"]["lr"], s)], table[("C", picks["C"]["lr"], s)]
        a_star = min(at_step(b, 300, "pass1"), at_step(c, 300, "pass1"))
        row = {"seed": s, "a_star": a_star}
        for arm in sorted({k[0] for k in table}):
            r = table[(arm, picks[arm]["lr"], s)]
            row[arm] = {"forget_matched": forget_at(r, a_star),
                        "forget_300": at_step(r, 300, "loss_val_fwe") - r[0]["loss_val_fwe"],
                        "gain": at_step(r, 300, "pass1") - r[0]["pass1"],
                        "kl_300": at_step(r, 300, "kl_exact"), "update_norm_300": at_step(r, 300, "update_norm")}
        per_seed.append(row)
    out = {"per_seed": per_seed}
    for label, key in (("matched", "forget_matched"), ("steps300", "forget_300")):
        d = [p["B"][key] - p["C"][key] for p in per_seed if p["B"][key] is not None and p["C"][key] is not None]
        m, sd, n = mean_sd(d)
        out[f"forget_B_minus_C_{label}"] = {"diffs": d, "mean": m, "sd": sd, "n": n,
                                            "exceeds_2sd": (m is not None and sd is not None and m > 2 * sd)}
    g = [p["B"]["gain"] - p["C"]["gain"] for p in per_seed]
    m, sd, n = mean_sd(g)
    half = D.tq(D.T975, n - 1) * sd / n ** 0.5
    out["gain_B_minus_C"] = {"diffs": g, "mean": m, "sd": sd, "ci95": [m - half, m + half],
                             "le0_or_within_noise": m <= 0 or (m - half) <= 0 <= (m + half)}
    fm = out["forget_B_minus_C_matched"]
    out["pass"] = bool(fm["n"] == 3 and fm["exceeds_2sd"] and out["gain_B_minus_C"]["le0_or_within_noise"])
    out["outcome"] = ("G3 PASS: at matched in-distribution accuracy B forgets more than C by > 2 paired-seed sd, "
                      "and B's gain is not above C's" if out["pass"] else
                      "G3 FAIL: " + ("B's extra forgetting at matched accuracy is not > 2 paired-seed sd"
                                     if not fm["exceeds_2sd"] else "B's gain exceeds C's beyond noise"))
    return out


def summary(table):
    rows = []
    for (arm, lr) in sorted({(k[0], k[1]) for k in table}):
        seeds = [table[(arm, lr, s)] for s in range(3) if (arm, lr, s) in table]
        stat = {}
        for key, f in (("pass1_300", lambda r: at_step(r, 300, "pass1")),
                       ("gain", lambda r: at_step(r, 300, "pass1") - r[0]["pass1"]),
                       ("forget_300", lambda r: at_step(r, 300, "loss_val_fwe") - r[0]["loss_val_fwe"]),
                       ("dmix_300", lambda r: at_step(r, 300, "loss_val_mix") - r[0]["loss_val_mix"]),
                       ("kl_300", lambda r: at_step(r, 300, "kl_exact")),
                       ("update_norm_300", lambda r: at_step(r, 300, "update_norm"))):
            m, sd, n = mean_sd([f(r) for r in seeds])
            stat[key] = {"mean": m, "sd": sd}
        rows.append({"arm": arm, "lr": lr, "n": len(seeds), **stat})
    return rows


def fmt(x, nd=4):
    return "—" if x is None else f"{x:.{nd}f}"


def markdown(rows, picks, g):
    lines = ["# W2 — SFT on the main tasks (generated by `analysis/phase15/w2.py`; do not edit)", "",
             "Seed mean ± sd over seeds 0–2; Δ = value at step 300 − step 0; forgetting = Δ val_fwe (nats).", "",
             "| arm | LR | pass1@300 | gain | Δ val_fwe | Δ val_mix | KL@300 | ‖Δθ‖@300 |", "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        star = " **(R8)**" if picks[r["arm"]]["lr"] == r["lr"] else ""
        lines.append(f"| {r['arm']} | {r['lr']:.0e}{star} | {fmt(r['pass1_300']['mean'], 3)} ± {fmt(r['pass1_300']['sd'], 3)} | "
                     f"{fmt(r['gain']['mean'], 3)} | {fmt(r['forget_300']['mean'])} ± {fmt(r['forget_300']['sd'])} | "
                     f"{fmt(r['dmix_300']['mean'])} | {fmt(r['kl_300']['mean'])} | {fmt(r['update_norm_300']['mean'], 2)} |")
    lines += ["", "## R8 picks", ""]
    for arm, p in picks.items():
        lines.append(f"- {arm}: {p['lr']:.0e} ({p['note']}); seed means " +
                     ", ".join(f"{lr:.0e} {v:.3f}" for lr, v in p["seed_mean_pass1_300"].items()))
    fm, fs, ga = g["forget_B_minus_C_matched"], g["forget_B_minus_C_steps300"], g["gain_B_minus_C"]
    lines += ["", "## G3", "",
              f"- a* per seed: {', '.join(fmt(p['a_star'], 3) for p in g['per_seed'])}",
              f"- forgetting B − C at matched accuracy: per seed {', '.join(fmt(x, 5) for x in fm['diffs'])}; "
              f"mean {fmt(fm['mean'], 5)}, sd {fmt(fm['sd'], 5)} (needs mean > 2 sd: {fm['exceeds_2sd']})",
              f"- secondary, matched steps (300): mean {fmt(fs['mean'], 5)}, sd {fmt(fs['sd'], 5)}",
              f"- gain B − C: per seed {', '.join(fmt(x, 3) for x in ga['diffs'])}; mean {fmt(ga['mean'], 3)}, "
              f"95% CI [{fmt(ga['ci95'][0], 3)}, {fmt(ga['ci95'][1], 3)}] (≤ 0 or within noise: {ga['le0_or_within_noise']})",
              "", f"**{g['outcome']}**", ""]
    return "\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--w2", default=str(ROOT / "results/phase15/w2"))
    p.add_argument("--log", action="store_true")
    p.add_argument("--log_r8", help="log only R8, under this label (e.g. an update after R8's extra runs)")
    a = p.parse_args(argv)
    table = runs(a.w2)
    picks = r8(table)
    g = g3(table, picks)
    rows = summary(table)
    out = {"runs": len(table), "rows": rows, "r8": {k: {**v, "seed_mean_pass1_300": {f"{lr:.0e}": m for lr, m in
                                                                                     v["seed_mean_pass1_300"].items()}}
                                                    for k, v in picks.items()}, "g3": g}
    Path(a.w2, "w2_table.json").write_text(json.dumps(out, indent=1) + "\n")
    (ROOT / "analysis/phase15/W2.md").write_text(markdown(rows, picks, g))
    if a.log_r8:
        D.log(f"R8 ({a.log_r8})", {"w2": a.w2, "runs": len(table)}, out["r8"], [])
    if a.log:
        names = [f"p15-w2-n-s{s}-{arm}-lr{lr:.0e}".replace("e-0", "e-") for (arm, lr, s) in table]
        D.log("R8", {"w2": a.w2, "runs": len(table)}, out["r8"], names)
        D.log("G3", {"w2": a.w2, "picks": {k: v["lr"] for k, v in picks.items()}}, g, names)
    print(json.dumps({"runs": len(table), "r8": {k: (v["lr"], v["note"]) for k, v in picks.items()},
                      "g3": g["outcome"]}, indent=1))


if __name__ == "__main__":
    main()
