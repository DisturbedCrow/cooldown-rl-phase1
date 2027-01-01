"""Phase 1.6 Part 3 analysis (PREREG P3.1-P3.4, A34): Paper C's tables, from committed logs only.

    python -m analysis.phase16.paperc [--log]

P3.1  six-seed set at RL LR (A 3e-5, B 1e-5, C 3e-5): seeds 0-2 = W3c (results/phase15/w3c), seeds 3-5 = W6's B and C
      (results/phase15/w6) with P3.1's A (results/phase16/c). R1 at every boundary on the seeds 3-5 set (A34: applied to
      the logged curves, in lockstep); B − A, C − A, B − C at 1,500 on 6 seeds (paired t, 95 % CI); the deduction test
      (B − A) − (C − A) = B − C with its CI.
P3.2  X1 A 3e-5, B 1e-5, C 1e-5 x seeds 0-2 (results/phase16/x1): R1 at each boundary; R2 per run (pre-RL pass@64 on X1
      from results/phase16/x1prerl when measured); gap curves; the reading "closes" / "persists" / "is unsaturated at
      the cap" by the PREREG definition.
P3.3  D 3e-5 x seeds 0-5 (results/phase16/d): R1 flatness of D; D − B TOST (R5's computation, margin ±0.02) at D's
      saturation step against B 1e-5 (W3c seeds 0-2, W6 seeds 3-5).
P3.4  step 300 vs 1,500 measurements of the A, B, C runs (results/phase16/fm/p16-fm-p34-*).
With ``--log`` every rule application is appended to results/phase16/decisions.jsonl (once per boundary).
Writes results/phase16/paperc/paperc.json and analysis/phase16/PAPERC.md.
"""
import argparse
import json
import math
from pathlib import Path
import statistics

from analysis.phase15 import decide as D
from analysis.phase16 import decide16 as D16
from analysis.phase16.predictor import kl_from_passk, loss_delta

ROOT = Path(__file__).resolve().parents[2]
R15, R16 = ROOT / "results/phase15", ROOT / "results/phase16"
OUT = R16 / "paperc"
MD = ROOT / "analysis/phase16/PAPERC.md"
BOUNDARIES = (300, 600, 900, 1200, 1500)


def main_set_runs(seed):
    if seed <= 2:
        return {"A": R15 / f"w3c/rl-p15-w3c-n-s{seed}-A-lr3e-5", "B": R15 / f"w3c/rl-p15-w3c-n-s{seed}-B-lr1e-5",
                "C": R15 / f"w3c/rl-p15-w3c-n-s{seed}-C-lr3e-5"}
    return {"A": R16 / f"c/rl-p16-c-n-s{seed}-A-lr3e-5", "B": R15 / f"w6/rl-p15-w6-n-s{seed}-B-lr1e-5",
            "C": R15 / f"w6/rl-p15-w6-n-s{seed}-C-lr3e-5"}


def reached(run, step):
    return step in D.curve(run)


def paired_t(diffs):
    n = len(diffs)
    if n < 2:
        return {"n": n, "mean": diffs[0] if diffs else None}
    m, sd = statistics.fmean(diffs), statistics.stdev(diffs)
    half = D.tq(D.T975, n - 1) * sd / math.sqrt(n)
    return {"n": n, "mean": m, "sd": sd, "ci95": [m - half, m + half], "positive": sum(d > 0 for d in diffs)}


def r1_series(arms, pairs, name):
    out = []
    for b in BOUNDARIES:
        if not all(reached(r, b) for runs in arms.values() for r in runs):
            break
        res = D.r1({"name": name, "arms": {a: [str(r) for r in rs] for a, rs in arms.items()}, "pairs": pairs}, b)
        out.append(res)
        if res["saturated"]:
            break
    return out


def p31():
    seeds = [s for s in range(6) if all((r / "eval.jsonl").exists() for r in main_set_runs(s).values())]
    s35 = [s for s in (3, 4, 5) if s in seeds]
    arms35 = {a: [main_set_runs(s)[a] for s in s35] for a in "ABC"}
    r1 = r1_series(arms35, [("B", "A"), ("B", "C"), ("C", "A")], "P3.1 seeds 3-5") if s35 else []
    at = {}
    for step in (300, 1500):
        rows = []
        for s in seeds:
            runs = main_set_runs(s)
            c = {a: D.curve(r).get(step) for a, r in runs.items()}
            if None not in c.values():
                rows.append({"seed": s, **c})
        at[step] = {"per_seed": rows, "B-A": paired_t([r["B"] - r["A"] for r in rows]),
                    "C-A": paired_t([r["C"] - r["A"] for r in rows]), "B-C": paired_t([r["B"] - r["C"] for r in rows]),
                    "deduction_(B-A)-(C-A)": paired_t([(r["B"] - r["A"]) - (r["C"] - r["A"]) for r in rows])}
    return {"seeds": seeds, "r1_seeds_3_5": r1, "at": at}


def x1_runs(seed):
    return {"A": R16 / f"x1/rl-p16-x1-n-s{seed}-A-lr3e-5", "B": R16 / f"x1/rl-p16-x1-n-s{seed}-B-lr1e-5",
            "C": R16 / f"x1/rl-p16-x1-n-s{seed}-C-lr1e-5"}


def prerl_x1(seed, arm):
    for f in R16.glob(f"x1prerl/*/n-s{seed}-{arm}/passk_after.json"):
        try:
            return json.loads(f.read_text())["overall"]["pass64"]
        except (KeyError, json.JSONDecodeError):
            pass
    return None


def p32():
    seeds = [s for s in (0, 1, 2) if all((r / "eval.jsonl").exists() for r in x1_runs(s).values())]
    if not seeds:
        return {"seeds": []}
    arms = {a: [x1_runs(s)[a] for s in seeds] for a in "ABC"}
    r1 = r1_series(arms, [("B", "A"), ("B", "C"), ("C", "A")], "P3.2 X1")
    r2 = []
    for b in [x["boundary"] for x in r1]:
        for s in seeds:
            for a, run in x1_runs(s).items():
                p64 = prerl_x1(s, a)
                if p64 is not None:
                    r2.append(D.r2(run, b, p64))
    means = {a: D.seed_mean([str(r) for r in rs]) for a, rs in arms.items()}
    gaps = {p: {st: means[p[0]][st] - means[p[2]][st] for st in sorted(set(means[p[0]]) & set(means[p[2]]))}
            for p in ("B-A", "B-C", "C-A")}
    reading = None
    if r1:
        last = r1[-1]
        g = {k: v["gap"] for k, v in last["pairs"].items()}
        if last["saturated"]:
            reading = "closes" if abs(g["B-A"]) <= 0.03 and abs(g["B-C"]) <= 0.03 else "persists"
        elif last["boundary"] >= 1500:
            reading = "is unsaturated at the cap"
    curves = {}  # the X1 gap curves: per-seed paired gaps at each boundary
    for step in BOUNDARIES:
        rows = []
        for s in seeds:
            c = {a: D.curve(r).get(step) for a, r in x1_runs(s).items()}
            if None not in c.values():
                rows.append({"seed": s, **c})
        if rows:
            curves[step] = {"per_seed": rows, "B-A": paired_t([r["B"] - r["A"] for r in rows]),
                            "B-C": paired_t([r["B"] - r["C"] for r in rows]), "C-A": paired_t([r["C"] - r["A"] for r in rows])}
    return {"seeds": seeds, "r1": r1, "r2": r2, "gaps": gaps, "reading": reading, "init_check": x1_init_check(),
            "curves": curves,
            "r2_note": None if r2 else "pre-RL pass@64 on X1 not measured yet: R2 not evaluable"}


def x1_init_check():
    """P3.2: each finished X1 run's run.init_sha256 must equal its Phase 1 X1 run's (results/stage4/azure/rl-x1-*)."""
    out = {}
    for s in (0, 1, 2):
        for a, run in x1_runs(s).items():
            cfg, ref = run / "config.json", ROOT / "results/stage4/azure" / run.name.replace("rl-p16-x1-", "rl-x1-") / "config.json"
            if not cfg.exists():
                continue
            mine = json.loads(cfg.read_text()).get("run", {}).get("init_sha256")
            theirs = json.loads(ref.read_text()).get("run", {}).get("init_sha256") if ref.exists() else None
            out[run.name] = {"init_sha256": mine, "phase1": theirs, "match": mine is not None and mine == theirs}
    return out


def d_runs(seed):
    return R16 / f"d/rl-p16-d-n-s{seed}-D-lr3e-5"


def b_runs(seed):
    return main_set_runs(seed)["B"]


def p33():
    seeds = [s for s in range(6) if (d_runs(s) / "eval.jsonl").exists()]
    if not seeds:
        return {"seeds": []}
    r1 = r1_series({"D": [d_runs(s) for s in seeds]}, [], "P3.3 D")
    sat = r1[-1]["boundary"] if r1 and (r1[-1]["saturated"] or r1[-1]["boundary"] >= 1500) else None
    tost = None
    if sat and len(seeds) == 6:
        tost = D.r5([str(d_runs(s)) for s in range(6)], [str(b_runs(s)) for s in range(6)], sat)
    return {"seeds": seeds, "r1": r1, "saturation_step": sat, "tost_D_minus_B": tost}


def p34():
    rows = []
    for f in sorted(R16.glob("fm/p16-fm-p34-*/*/fm.json")):
        d = json.loads(f.read_text())
        if not d.get("ok"):
            continue
        m = f.parent
        pk = json.loads((m / "passk/passk_after.json").read_text()) if (m / "passk/passk_after.json").exists() else {}
        rows.append({"run": d["name"], "step": d["step"], "norm": d["norm"], "dfwe_L32": loss_delta(m / "loss32.json"),
                     "dfwe_L512": loss_delta(m / "loss.json"), "kl": kl_from_passk(m / "passk/passk_after.json"),
                     **{k: pk.get("overall", {}).get(k) for k in ("pass1", "pass8", "pass64", "pass1_greedy")}})
    return {"rows": rows}


def f(x, nd=4):
    return "—" if x is None else f"{x:+.{nd}f}"


def stat(st, nd=3):
    if not st or st.get("n", 0) < 2:
        return "—"
    return (f"{st['mean']:+.{nd}f} ± {st['sd']:.{nd}f} (n {st['n']}, {st['positive']}/{st['n']} > 0; 95% CI "
            f"[{st['ci95'][0]:+.{nd}f}, {st['ci95'][1]:+.{nd}f}])")


def markdown(res):
    L = ["# Phase 1.6 Part 3 — Paper C: cooldown is a head start, not a handicap, for on-policy RL", "",
         "Generated by `analysis/phase16/paperc.py` from committed logs; do not edit. pass@1 = `eval.jsonl` `pass1` (T = 1, "
         "8 samples, 512 held-out problems). PREREG P3.1–P3.4, A34.", "", "## P3.1 — six-seed gaps (A 3e-5, B 1e-5, C 3e-5)", ""]
    a = res["p31"]
    L.append(f"Seeds with all three arms: {a['seeds']}.")
    for r in a["r1_seeds_3_5"]:
        pairs = ", ".join(f"{k} gap {v['gap']:+.3f} rise {v['gaprise200']:+.3f}" for k, v in r["pairs"].items())
        arms = ", ".join(f"{k} rise {v['rise200']:+.3f} range {v['range200']:.3f}" for k, v in r["arms"].items())
        L.append(f"- R1 at {r['boundary']} (seeds 3–5): **{r['outcome']}** — {arms}; {pairs}")
    L += ["", "| step | B − A | C − A | B − C | (B − A) − (C − A) |", "| --- | --- | --- | --- | --- |"]
    for step, v in a["at"].items():
        L.append(f"| {step} | {stat(v['B-A'])} | {stat(v['C-A'])} | {stat(v['B-C'])} | {stat(v['deduction_(B-A)-(C-A)'])} |")
    b = res["p32"]
    L += ["", "## P3.2 — X1 (harder set): does B's lead at 300 close?", ""]
    if b.get("seeds"):
        for r in b["r1"]:
            pairs = ", ".join(f"{k} gap {v['gap']:+.3f} rise {v['gaprise200']:+.3f}" for k, v in r["pairs"].items())
            L.append(f"- R1 at {r['boundary']}: **{r['outcome']}** — {pairs}")
        L.append(f"- R2: {b['r2_note'] or str(sum(x['collapsed'] for x in b['r2'])) + ' collapsed of ' + str(len(b['r2']))}")
        ic = b.get("init_check", {})
        bad = [n for n, v in ic.items() if not v["match"]]
        L.append(f"- init_sha256 equal to the Phase 1 X1 run's: {len(ic) - len(bad)} of {len(ic)} finished runs"
                 + (f" (differs: {', '.join(bad)})" if bad else ""))
        L.append(f"- **Reading: B's lead at 300 {b['reading'] or '— (not decided yet)'}.**")
        if b.get("curves"):
            L += ["", "| step | B − A | B − C | C − A | per seed B − A |", "| --- | --- | --- | --- | --- |"]
            for step, v in b["curves"].items():
                ps = ", ".join(f"s{r['seed']} {r['B'] - r['A']:+.3f}" for r in v["per_seed"])
                L.append(f"| {step} | {stat(v['B-A'])} | {stat(v['B-C'])} | {stat(v['C-A'])} | {ps} |")
    else:
        L.append("*No X1 run finished yet.*")
    c = res["p33"]
    L += ["", "## P3.3 — D to saturation and the D − B TOST", ""]
    if c.get("seeds"):
        for r in c["r1"]:
            L.append(f"- R1 (D) at {r['boundary']}: **{r['outcome']}**")
        t = c.get("tost_D_minus_B")
        L.append(f"- D − B TOST at step {c['saturation_step']}: " + ("—" if not t else
                 f"mean {t['mean']:+.4f}, 90% CI [{t['ci90'][0]:+.4f}, {t['ci90'][1]:+.4f}], n {t['n']}: **{t['outcome']}**"))
    else:
        L.append("*No D run finished yet.*")
    d = res["p34"]
    L += ["", "## P3.4 — step 300 vs 1,500 (same runs, same tools)", "",
          "| run | step | ‖Δθ‖ | Δ val_fwe L512 | Δ val_fwe L32 | kl_exact | pass@1 | pass@8 | pass@64 |",
          "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in d["rows"]:
        L.append(f"| {r['run']} | {r['step']} | {r['norm']:.2f} | {f(r['dfwe_L512'])} | {f(r['dfwe_L32'])} | {f(r['kl'])} | "
                 f"{f(r['pass1'], 3)} | {f(r['pass8'], 3)} | {f(r['pass64'], 3)} |")
    return "\n".join(L) + "\n"


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--log", action="store_true")
    args = p.parse_args(argv)
    res = {"p31": p31(), "p32": p32(), "p33": p33(), "p34": p34()}
    if args.log:
        for key, rows in (("P3.1-R1", res["p31"]["r1_seeds_3_5"]), ("P3.2-R1", res["p32"].get("r1", [])),
                          ("P3.3-R1", res["p33"].get("r1", []))):
            for r in rows:
                tag = f"{key}@{r['boundary']}"
                if not D16.logged(tag):
                    D16.log(tag, {"set": r["set"], "boundary": r["boundary"]}, r["outcome"], [], r)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "paperc.json").write_text(json.dumps(res, indent=1, default=str) + "\n")
    MD.write_text(markdown(res))
    print(json.dumps({"p31_seeds": res["p31"]["seeds"], "p32": res["p32"].get("seeds"), "p33": res["p33"].get("seeds"),
                      "p34": len(res["p34"]["rows"])}))
    return res


if __name__ == "__main__":
    main()
