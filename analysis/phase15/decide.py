"""The Phase 1.5 decision rules R1, R2, R3, R5, R7 (configs/phase15/PREREG.md, amendments A3, A4), applied mechanically.

    python -m analysis.phase15.decide r1 --spec SET.json --boundary 300 [--log]
    python -m analysis.phase15.decide r2 --run DIR --boundary 300 --prerl_pass64 0.99 [--log]
    python -m analysis.phase15.decide r3 --new DIR... --base DIR... [--step 300] [--log]
    python -m analysis.phase15.decide r5 --x DIR... --b DIR... --step S [--log]
    python -m analysis.phase15.decide r7 --hw ORIG:REPL ... --rlseed GROUP=DIR,DIR,DIR ... [--log]

A set spec (R1) is JSON: {"name": ..., "arms": {"A": [run dirs, seed order], ...}, "pairs": [["B", "A"], ...]}; a
pair [X, Y] is the gap X − Y. Every function takes run folders with ``eval.jsonl`` (and ``steps.jsonl``) as rl.grpo
writes them. ``--log`` appends ``{time, rule, inputs, outcome, runs_affected}`` to results/phase15/decisions.jsonl.
Metric: ``pass1`` of eval.jsonl (pass@1 at T = 1 from 8 samples), seed mean over an arm's runs.
"""
import argparse
import json
import math
from pathlib import Path
import statistics
import time

ROOT = Path(__file__).resolve().parents[2]
LOG = ROOT / "results/phase15/decisions.jsonl"
# Student t quantiles (two-sided 90% = one-sided 0.95; two-sided 95% = 0.975), df 1-30.
T95 = {1: 6.314, 2: 2.920, 3: 2.353, 4: 2.132, 5: 2.015, 6: 1.943, 7: 1.895, 8: 1.860, 9: 1.833, 10: 1.812,
       11: 1.796, 12: 1.782, 13: 1.771, 14: 1.761, 15: 1.753, 16: 1.746, 17: 1.740, 18: 1.734, 19: 1.729,
       20: 1.725, 25: 1.708, 30: 1.697}
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
        11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131, 16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093,
        20: 2.086, 25: 2.060, 30: 2.042}
FLAT_RISE, FLAT_RANGE, SETTLED, DEAD_FRAC, DEAD_STEPS = 0.010, 0.020, 0.010, 0.90, 50
WINDOW = 200
CAP = 1500
R3_BAND = 0.028
R5_MARGIN = 0.02
R7_HW, R7_RLSEED = 0.03, 0.02


def tq(table, df):
    keys = sorted(table)
    return table[max(k for k in keys if k <= df)] if df >= 1 else math.inf


def read_jsonl(path):
    p = Path(path)
    if not p.exists():
        return []
    rows = []
    for line in p.read_text().splitlines():
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass  # a line cut by a kill (the last one) is skipped, as rl.grpo does
    return rows


def curve(run, key="pass1"):
    return {int(r["step"]): float(r[key]) for r in read_jsonl(Path(run) / "eval.jsonl") if key in r}


def seed_mean(runs, key="pass1"):
    """{step: mean over runs} on the steps every run has."""
    curves = [curve(r, key) for r in runs]
    common = set.intersection(*(set(c) for c in curves)) if curves else set()
    return {s: statistics.fmean(c[s] for c in curves) for s in sorted(common)}


def ols(xs, ys):
    """(slope, residual sd, slope standard error)."""
    n = len(xs)
    mx, my = statistics.fmean(xs), statistics.fmean(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    resid = [y - (my + slope * (x - mx)) for x, y in zip(xs, ys)]
    s = math.sqrt(sum(r * r for r in resid) / (n - 2)) if n > 2 else 0.0
    return slope, s, s / math.sqrt(sxx)


def window_steps(steps, boundary):
    return [s for s in steps if boundary - WINDOW < s <= boundary]


def arm_window(mean, boundary):
    steps = window_steps(mean, boundary)
    if len(steps) < 3:
        raise SystemExit(f"only {len(steps)} eval points in ({boundary - WINDOW}, {boundary}]")
    ys = [mean[s] for s in steps]
    slope, sigma, se = ols(steps, ys)
    return {"steps": steps, "rise200": slope * WINDOW, "range200": max(ys) - min(ys), "sigma_hat": sigma,
            "rise200_ci95": [(slope - tq(T975, len(steps) - 2) * se) * WINDOW,
                             (slope + tq(T975, len(steps) - 2) * se) * WINDOW]}


def signal_dead(run, boundary):
    rows = {int(r["step"]): r for r in read_jsonl(Path(run) / "steps.jsonl")}
    last = [rows.get(s) for s in range(boundary - DEAD_STEPS + 1, boundary + 1)]
    return all(r is not None and r.get("zero_adv_group_frac") is not None and r["zero_adv_group_frac"] > DEAD_FRAC
               for r in last)


def r1(spec, boundary):
    arms = {}
    means = {a: seed_mean(runs) for a, runs in spec["arms"].items()}
    for a, runs in spec["arms"].items():
        w = arm_window(means[a], boundary)
        dead = [signal_dead(r, boundary) for r in runs]
        w["signal_dead"] = dead
        w["flat"] = (w["rise200"] < FLAT_RISE and w["range200"] < FLAT_RANGE) or all(dead)
        arms[a] = w
    pairs = {}
    for x, y in spec.get("pairs", []):
        common = sorted(set(means[x]) & set(means[y]))
        gap = {s: means[x][s] - means[y][s] for s in common}
        steps = window_steps(gap, boundary)
        slope, sigma, se = ols(steps, [gap[s] for s in steps])
        pairs[f"{x}-{y}"] = {"gap": gap.get(boundary), "gaprise200": slope * WINDOW, "sigma_hat": sigma,
                             "settled": abs(slope * WINDOW) < SETTLED,
                             "catch_up_steps": (abs(gap[boundary]) / abs(slope)) if slope and boundary in gap else None}
    stop = all(a["flat"] for a in arms.values()) and all(p["settled"] for p in pairs.values())
    outcome = "stop: saturated" if stop else ("cap reached: not saturated at 1,500 steps" if boundary >= CAP
                                              else "continue: another 300 steps")
    return {"set": spec.get("name"), "boundary": boundary, "arms": arms, "pairs": pairs, "outcome": outcome,
            "saturated": stop}


def r2(run, boundary, prerl_pass64):
    rows = {int(r["step"]): r for r in read_jsonl(Path(run) / "steps.jsonl")}
    last = [rows[s] for s in range(boundary - 24, boundary + 1) if s in rows]
    ent = statistics.fmean(r["entropy"] for r in last)
    zero = statistics.fmean(r["zero_adv_group_frac"] for r in last)
    p1 = curve(run).get(boundary)
    clauses = {"entropy_below_0.005": ent < 0.005, "pass1_below_pass64_minus_0.10": p1 < prerl_pass64 - 0.10,
               "zero_adv_above_0.80": zero > 0.80}
    return {"run": str(run), "boundary": boundary, "entropy_mean25": ent, "zero_adv_mean25": zero, "pass1": p1,
            "prerl_pass64": prerl_pass64, "clauses": clauses, "collapsed": all(clauses.values())}


def r3(new_runs, base_runs, step=300):
    new = statistics.fmean(curve(r)[step] for r in new_runs)
    base = statistics.fmean(curve(r)[step] for r in base_runs)
    delta = new - base
    outcome = ("move the pick up (amendment; run the next grid point)" if delta > R3_BAND else
               "keep the pick; the new point is the edge check" if delta >= -R3_BAND else
               "keep the pick; it is interior")
    return {"step": step, "mean_new": new, "mean_base": base, "delta": delta, "band": R3_BAND, "outcome": outcome}


def paired(xs, bs, step):
    d = [curve(x)[step] - curve(b)[step] for x, b in zip(xs, bs)]
    n = len(d)
    mean = statistics.fmean(d)
    sd = statistics.stdev(d) if n > 1 else math.nan
    return d, n, mean, sd


def r5(xs, bs, step, margin=R5_MARGIN):
    d, n, mean, sd = paired(xs, bs, step)
    half = tq(T95, n - 1) * sd / math.sqrt(n)
    lo, hi = mean - half, mean + half
    if n < 6:
        outcome = f"underpowered at n = {n} (no verdict; R5 is read once at n = 6)"
    elif -margin < lo and hi < margin:
        outcome = "equivalent"
    elif lo > 0 or hi < 0:
        outcome = ("non-equivalent" if (lo >= margin or hi <= -margin) else "X - B != 0") + f" ({'+' if mean > 0 else '-'})"
    else:
        outcome = f"not equivalent at +-{margin}; |difference| <= {max(abs(lo), abs(hi)):.4f}"
    return {"step": step, "per_seed": d, "n": n, "mean": mean, "sd": sd, "ci90": [lo, hi], "margin": margin,
            "outcome": outcome}


def final(run):
    c = curve(run)
    return c[max(c)]


def r7(hw_pairs, rlseed_groups):
    hw = {f"{o}|{r}": final(r) - final(o) for o, r in hw_pairs}
    rs = {}
    for name, runs in rlseed_groups.items():
        vals = [final(r) for r in runs]
        rs[name] = {"finals": vals, "sd": statistics.stdev(vals) if len(vals) > 1 else math.nan}
    fail = any(abs(v) > R7_HW for v in hw.values()) or any(g["sd"] > R7_RLSEED for g in rs.values())
    var_rl = statistics.fmean(g["sd"] ** 2 for g in rs.values()) if rs else math.nan
    return {"hardware_diffs": hw, "rl_seed": rs, "pooled_rl_var": var_rl, "fail": fail,
            "outcome": ("G6 fail: pooled CIs everywhere (A4: not a NO-GO by itself)" if fail
                        else "G6 pass: Phase 1 CIs stand; decomposition reported")}


def log(rule, inputs, result, runs):
    LOG.parent.mkdir(parents=True, exist_ok=True)
    row = {"time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "rule": rule, "inputs": inputs,
           "outcome": result.get("outcome"), "result": result, "runs_affected": runs}
    with LOG.open("a") as f:
        f.write(json.dumps(row) + "\n")
    return row


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="rule", required=True)
    a = sub.add_parser("r1"); a.add_argument("--spec", required=True); a.add_argument("--boundary", type=int, required=True)
    b = sub.add_parser("r2"); b.add_argument("--run", required=True); b.add_argument("--boundary", type=int, required=True)
    b.add_argument("--prerl_pass64", type=float, required=True)
    c = sub.add_parser("r3"); c.add_argument("--new", nargs="+", required=True); c.add_argument("--base", nargs="+", required=True)
    c.add_argument("--step", type=int, default=300)
    d = sub.add_parser("r5"); d.add_argument("--x", nargs="+", required=True); d.add_argument("--b", nargs="+", required=True)
    d.add_argument("--step", type=int, required=True)
    e = sub.add_parser("r7"); e.add_argument("--hw", nargs="*", default=[], metavar="ORIG:REPL")
    e.add_argument("--rlseed", nargs="*", default=[], metavar="GROUP=DIR,DIR,...")
    for s in (a, b, c, d, e):
        s.add_argument("--log", action="store_true")
    args = p.parse_args(argv)
    if args.rule == "r1":
        spec = json.loads(Path(args.spec).read_text())
        res, inputs, runs = r1(spec, args.boundary), {"spec": spec, "boundary": args.boundary}, \
            [r for rs in spec["arms"].values() for r in rs]
    elif args.rule == "r2":
        res, inputs, runs = r2(args.run, args.boundary, args.prerl_pass64), vars(args), [args.run]
    elif args.rule == "r3":
        res, inputs, runs = r3(args.new, args.base, args.step), vars(args), args.new
    elif args.rule == "r5":
        res, inputs, runs = r5(args.x, args.b, args.step), vars(args), args.x + args.b
    else:
        hw = [tuple(x.split(":", 1)) for x in args.hw]
        groups = {g.split("=", 1)[0]: g.split("=", 1)[1].split(",") for g in args.rlseed}
        res, inputs, runs = r7(hw, groups), vars(args), [r for pair in hw for r in pair]
    inputs = {k: v for k, v in inputs.items() if k != "log"}
    if args.log:
        log(args.rule.upper(), inputs, res, runs)
    print(json.dumps(res, indent=1, default=str))
    return res


if __name__ == "__main__":
    main()
