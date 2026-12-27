"""Stage 4 after wave 2: H2, H6, H3 on Track N, the X1 and KL extensions, Track S RL. Tables only (figures in
analysis/fig_stage4_wave2.py).

    python analysis/stage4_wave2.py [--results results] [--out results/stage4/wave2_table.json]

Runs: results/stage4/{sweep,wave2,colab,azure,kl,x1}/<run>/{segment.json,eval.jsonl}. A run **counts** if it reached
step 300 with at most 1% (3) of its steps skipped (RL_LR_PREREG.md). When a job has more than one counted copy (a job run
in two lanes), the first folder in that order is used and the others are listed as duplicates (a free hardware check).
Primary metric (EXPERIMENT_SPEC.md §7, RL_LR_PREREG.md): pass@1 at T = 1 on the 512 held-out problems, 8 samples each;
Δ = pass@1 at step 300 − pass@1 at step 0. Picks: A 3e-5, B 1e-5 (results/stage4/rl_lr_pick.json); the other arms ran at
both. Every statistic is over the three seeds: mean, sample sd, 95% t-interval, and paired-by-seed differences.

"2 seed-std" (the spec's GO gap) is not defined further in the spec; it is reported two ways, written here before any
wave-2 number was read: |mean paired difference| / pooled seed sd of the two arms' final pass@1, and / sd of the paired
differences. GPU per run: results/stage4/run_gpu.json when present, else the lane's default.
"""
import argparse
import json
import math
from pathlib import Path
import re
import statistics

ROOT = Path(__file__).resolve().parents[1]
FOLDERS = ("sweep", "wave2", "colab", "azure", "kl", "x1")
DEFAULT_GPU = {"sweep": "Kaggle T4", "wave2": "Kaggle T4", "colab": "Colab T4", "azure": "Azure T4", "kl": "Kaggle T4",
               "x1": "Kaggle T4"}
NAME = re.compile(r"^rl-(?:(?P<ext>kl|x1)-)?(?P<track>n|s)(?:-s(?P<seed>\d))?-(?P<arm>[A-Za-z0-9]+)-lr(?P<lr>[0-9.e-]+)$")
ARMS = ("A", "B", "Bp", "F", "C", "D", "E05", "E10", "E25", "E50")
PICK = {"A": 3e-5, "B": 1e-5}
LRS = (3e-5, 1e-5)
E_FRACTION = {"C": 0.0, "E05": 0.05, "E10": 0.10, "E25": 0.25, "E50": 0.50, "B": 1.0}
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571}


def jl(p):
    rows = []
    for line in Path(p).read_text().splitlines() if Path(p).exists() else []:
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return rows


def stats(xs):
    xs = [x for x in xs if x is not None]
    n = len(xs)
    if n == 0:
        return {"n": 0}
    m = statistics.fmean(xs)
    sd = statistics.stdev(xs) if n > 1 else None
    ci = T975[n - 1] * sd / math.sqrt(n) if sd is not None else None
    return {"n": n, "mean": m, "sd": sd, "ci95": [m - ci, m + ci] if ci is not None else None}


def ranks(v):
    order = sorted(range(len(v)), key=lambda i: v[i])
    r = [0.0] * len(v)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return r


def spearman(x, y):
    if len(x) < 3:
        return None
    rx, ry = ranks(x), ranks(y)
    mx, my = statistics.fmean(rx), statistics.fmean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    return num / den if den else None


def load_runs(results):
    gpu_map = json.loads((results / "stage4/run_gpu.json").read_text()) if (results / "stage4/run_gpu.json").exists() else {}
    runs, duplicates, not_counted = {}, [], []
    for folder in FOLDERS:
        base = results / "stage4" / folder
        for d in sorted(base.glob("rl-*")) if base.exists() else []:
            m = NAME.match(d.name)
            if not m or not (d / "segment.json").exists():
                continue
            seg = json.loads((d / "segment.json").read_text())
            ev = jl(d / "eval.jsonl")
            counted = seg.get("finished") and seg.get("step") == 300 and (seg.get("skipped") or 0) <= 3
            if not counted:
                not_counted.append({"run": d.name, "folder": folder, "step": seg.get("step"), "skipped": seg.get("skipped")})
                continue
            first = next((e for e in ev if e["step"] == 0), None)
            last = next((e for e in reversed(ev) if e["step"] == 300), None)
            row = {"run": d.name, "folder": folder, "gpu": gpu_map.get(d.name, DEFAULT_GPU[folder]),
                   "ext": m["ext"], "track": m["track"], "seed": int(m["seed"]) if m["seed"] is not None else None,
                   "arm": m["arm"], "lr": float(m["lr"]), "pre": first and first["pass1"], "final": last and last["pass1"],
                   "pre_greedy": first and first.get("pass1_greedy"), "final_greedy": last and last.get("pass1_greedy"),
                   "final_pass8": last and last.get("pass8"), "skipped": seg.get("skipped", 0)}
            row["delta"] = row["final"] - row["pre"] if row["final"] is not None and row["pre"] is not None else None
            key = (row["ext"], row["track"], row["seed"], row["arm"], row["lr"])
            if key in runs:
                duplicates.append({"kept": runs[key]["run"] + "@" + runs[key]["folder"], "also": f"{d.name}@{folder}",
                                   "final_kept": runs[key]["final"], "final_also": row["final"], "gpu_also": row["gpu"]})
                continue
            runs[key] = row
    return runs, duplicates, not_counted


def per_seed(runs, arm, lr, ext=None, track="n"):
    return {s: runs.get((ext, track, s, arm, lr)) for s in (0, 1, 2)}


def arm_table(runs, ext=None):
    out = {}
    for arm in ARMS:
        for lr in LRS:
            ps = per_seed(runs, arm, lr, ext)
            if not any(ps.values()):
                continue
            out[f"{arm}@{lr:.0e}"] = {"arm": arm, "lr": lr,
                                      "final": {s: r and r["final"] for s, r in ps.items()},
                                      "delta": {s: r and r["delta"] for s, r in ps.items()},
                                      "pre": {s: r and r["pre"] for s, r in ps.items()},
                                      "gpu": {s: r and r["gpu"] for s, r in ps.items()},
                                      "final_stats": stats([r and r["final"] for r in ps.values()]),
                                      "delta_stats": stats([r and r["delta"] for r in ps.values()])}
    return out


def best_lr(table, arm):
    """The LR with the highest mean final pass@1 among those with all three seeds counted (the wave-1 pick rule)."""
    cands = [(v["final_stats"]["mean"], v["lr"]) for v in table.values() if v["arm"] == arm and v["final_stats"]["n"] == 3]
    return max(cands)[1] if cands else None


def paired(table, x_key, y_key, field="final"):
    x, y = table.get(x_key), table.get(y_key)
    if not x or not y:
        return None
    diffs, same_gpu = {}, {}
    for s in (0, 1, 2):
        if x[field][s] is not None and y[field][s] is not None:
            diffs[s] = x[field][s] - y[field][s]
            same_gpu[s] = x["gpu"][s] == y["gpu"][s]
    st = stats(list(diffs.values()))
    sx, sy = x["final_stats"].get("sd"), y["final_stats"].get("sd")
    pooled = math.sqrt((sx ** 2 + sy ** 2) / 2) if sx is not None and sy is not None else None
    signs = {math.copysign(1, d) for d in diffs.values() if d != 0}
    out = {"x": x_key, "y": y_key, "field": field, "per_seed": diffs, "stats": st, "all_same_sign": len(signs) == 1 and len(diffs) == 3,
           "gap_in_pooled_seed_sd": abs(st["mean"]) / pooled if pooled and st["n"] else None,
           "gap_in_diff_sd": abs(st["mean"]) / st["sd"] if st.get("sd") else None,
           "same_gpu_per_seed": same_gpu}
    same = [d for s, d in diffs.items() if same_gpu[s]]
    out["stats_same_gpu_only"] = stats(same)
    return out


def h2(table):
    """H2: after RL, is final pass@1(B) < pass@1(A or C or D)? B at its pick; A at its pick; C, D at their better LR and
    at both LRs."""
    b = f"B@{PICK['B']:.0e}"
    rows = {"A_vs_B": paired(table, f"A@{PICK['A']:.0e}", b)}
    for arm in ("C", "D", "Bp", "F", "E05", "E10", "E25", "E50"):
        lr = best_lr(table, arm)
        if lr is not None:
            rows[f"{arm}(best {lr:.0e})_vs_B"] = paired(table, f"{arm}@{lr:.0e}", b)
        for lr2 in LRS:
            if f"{arm}@{lr2:.0e}" in table:
                rows[f"{arm}@{lr2:.0e}_vs_B"] = paired(table, f"{arm}@{lr2:.0e}", b)
    rows["A_vs_B_delta"] = paired(table, f"A@{PICK['A']:.0e}", b, "delta")
    return rows


def h6(table):
    """Dose: final pass@1 after RL against the cooldown fraction (C 0 … E50 0.5, B 1.0), per LR, seed means and seeds."""
    out = {}
    for lr in LRS:
        pts = [(E_FRACTION[a], table[f"{a}@{lr:.0e}"]["final_stats"].get("mean")) for a in E_FRACTION
               if f"{a}@{lr:.0e}" in table and table[f"{a}@{lr:.0e}"]["final_stats"]["n"] == 3]
        per_seed_rho = {}
        for s in (0, 1, 2):
            sp = [(E_FRACTION[a], table[f"{a}@{lr:.0e}"]["final"][s]) for a in E_FRACTION
                  if f"{a}@{lr:.0e}" in table and table[f"{a}@{lr:.0e}"]["final"][s] is not None]
            per_seed_rho[s] = spearman([p[0] for p in sp], [p[1] for p in sp]) if len(sp) >= 4 else None
        steps = [b[1] - a[1] for a, b in zip(pts, pts[1:])]
        out[f"{lr:.0e}"] = {"points": pts, "spearman_mean": spearman([p[0] for p in pts], [p[1] for p in pts]) if len(pts) >= 4 else None,
                            "spearman_per_seed": per_seed_rho,
                            "monotone": (all(x <= 0 for x in steps) or all(x >= 0 for x in steps)) if len(pts) == 6 else None,
                            "complete": len(pts) == 6}
    return out


def h3(table, results):
    """Δ against starting flatness (Stage 3 measures) across arms × seeds, per LR (Spearman ρ)."""
    path = results / "stage3/measures_all.json"
    if not path.exists():
        return {"missing": str(path)}
    rows = {(r["arm"], r["seed"]): r for r in json.loads(path.read_text())["rows"]}
    keys = {"trace": lambda r: r.get("trace"), "lambda_max": lambda r: r.get("lambda_max"),
            "entropy": lambda r: r.get("entropy"),
            "density_wide_0.1_both": lambda r: ((r.get("density_wide") or {}).get("0.1") or {}).get("both")}
    out = {}
    for lr in LRS:
        pts = []
        for v in table.values():
            if v["lr"] != lr:
                continue
            for s in (0, 1, 2):
                m = rows.get((v["arm"], s))
                if v["delta"][s] is not None and m:
                    pts.append((v["arm"], s, v["delta"][s], m))
        pre = [(v["pre"][s], v["delta"][s]) for v in table.values() if v["lr"] == lr for s in (0, 1, 2)
               if v["pre"][s] is not None and v["delta"][s] is not None]
        out[f"{lr:.0e}"] = {"n_points": len(pts),
                            "delta_vs_pre_pass1": spearman([a for a, _ in pre], [b for _, b in pre]),  # headroom confound
                            **{
            k: spearman([f(p[3]) for p in pts if f(p[3]) is not None], [p[2] for p in pts if f(p[3]) is not None])
            for k, f in keys.items()}}
    return out


def x1_reading(runs):
    """EXTENSIONS_PREREG.md: per seed Δ_A − Δ_B on the X1 tasks; persists = mean > 0 and all three the same sign,
    vanishes = mean ≤ 0, else mixed."""
    a = per_seed(runs, "A", PICK["A"], "x1")
    b = per_seed(runs, "B", PICK["B"], "x1")
    c = per_seed(runs, "C", PICK["B"], "x1")
    diffs = {s: a[s]["delta"] - b[s]["delta"] for s in (0, 1, 2) if a[s] and b[s]}
    st = stats(list(diffs.values()))
    if st["n"] < 3:
        reading = f"incomplete ({st['n']}/3 seed pairs)"
    elif st["mean"] > 0 and all(d > 0 for d in diffs.values()):
        reading = "persists"
    elif st["mean"] <= 0:
        reading = "vanishes"
    else:
        reading = "mixed"
    return {"dA_minus_dB_per_seed": diffs, "stats": st, "reading": reading,
            "final": {arm: {s: r and r["final"] for s, r in d.items()} for arm, d in (("A", a), ("B", b), ("C", c))},
            "delta": {arm: {s: r and r["delta"] for s, r in d.items()} for arm, d in (("A", a), ("B", b), ("C", c))}}


def kl_reading(runs):
    out = {}
    for arm in ("A", "B"):
        kl = per_seed(runs, arm, PICK[arm], "kl")
        base = per_seed(runs, arm, PICK[arm], None)
        out[arm] = {"final_kl": {s: r and r["final"] for s, r in kl.items()},
                    "final_kl0": {s: r and r["final"] for s, r in base.items()},
                    "kl_minus_kl0": stats([kl[s]["final"] - base[s]["final"] for s in (0, 1, 2) if kl[s] and base[s]])}
    a, b = (per_seed(runs, x, PICK[x], "kl") for x in ("A", "B"))
    out["A_minus_B_with_kl"] = stats([a[s]["final"] - b[s]["final"] for s in (0, 1, 2) if a[s] and b[s]])
    return out


def track_s(runs):
    return {f"{arm}@{lr:.0e}": {"final": r["final"], "pre": r["pre"], "delta": r["delta"], "gpu": r["gpu"]}
            for (ext, track, seed, arm, lr), r in sorted(runs.items(), key=lambda kv: str(kv[0])) if track == "s"}


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--results", default=str(ROOT / "results"))
    p.add_argument("--out", default=None)
    args = p.parse_args(argv)
    results = Path(args.results)
    runs, dups, nc = load_runs(results)
    table = arm_table(runs)
    report = {"counted_runs": len(runs), "track_n_main_counted": sum(1 for k in runs if k[0] is None and k[1] == "n"),
              "not_counted": nc, "duplicates": dups, "arms": table, "h2": h2(table), "h6": h6(table),
              "h3": h3(table, results), "x1": x1_reading(runs), "kl": kl_reading(runs), "track_s": track_s(runs)}
    out = Path(args.out or results / "stage4/wave2_table.json")
    out.write_text(json.dumps(report, indent=1, default=str) + "\n")
    print(f"{report['counted_runs']} counted runs ({report['track_n_main_counted']} Track N main), "
          f"{len(nc)} not counted, {len(dups)} duplicates -> {out}")
    for k, v in report["h2"].items():
        if v and v["stats"]["n"]:
            st = v["stats"]
            print(f"  H2 {k:24s} n={st['n']} mean {st['mean']:+.3f} sd {st['sd'] if st['sd'] is None else round(st['sd'], 3)} "
                  f"same sign {v['all_same_sign']} gap/pooled-sd {v['gap_in_pooled_seed_sd'] and round(v['gap_in_pooled_seed_sd'], 2)}")
    return report


if __name__ == "__main__":
    main()
