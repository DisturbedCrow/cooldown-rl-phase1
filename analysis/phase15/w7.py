"""W7 (PREREG A5, A20, A22, A24): the Track S table at SmolLM2's real batch, and the sign check against Track N.

    python -m analysis.phase15.w7 [--log]

Inputs (results/phase15/w7/): pre-RL pass@k (p15-w7-passk), RL runs rl-p15-w7-s-<arm> (RL seed 0) and the A24 RL-seed
replicates of A_S and B_S (-rlseed1/2), SFT p15-w7-s-<arm>-lr<lr> (R8: B_S sweep, A_S at the pick), measurements
(p15-w7-measure). R1 is read post hoc on the 300-step boundaries (A20): on RL seed 0 (A20's set) and, once the
replicates exist, on the seed means (A24). Sign check (A20/A24): X - B for X in A, C, D at step 300 and at the
saturation step counts only if |X - B| > 2 x the RL-seed sd (Track S's own max(sd_A, sd_B) over RL seeds {0, 1, 2}
once all are in, else Track N's 0.0032), else "within noise"; its sign is compared with Track N's.
Writes results/phase15/w7/w7_table.json and analysis/phase15/W7.md; --log only with every RL run at its saturation step.
"""
import argparse
import json
import statistics
from pathlib import Path

from analysis.phase15 import decide

ROOT = Path(__file__).resolve().parents[2]
W7 = ROOT / "results/phase15/w7"
RL = {"A": "rl-p15-w7-s-A-lr3e-5", "B": "rl-p15-w7-s-B-lr1e-5", "C": "rl-p15-w7-s-C-lr3e-5", "D": "rl-p15-w7-s-D-lr3e-5"}
TRACK_N_SD = 0.0032  # W3b's larger RL-seed sd (G6), A20
BOUNDARIES = (300, 600, 900, 1200, 1500)


def runs_of(arm, replicates=True):
    base = [W7 / RL[arm]]
    if replicates and arm in ("A", "B"):
        base += [W7 / f"{RL[arm]}-rlseed{s}" for s in (1, 2)]
    return [r for r in base if (r / "eval.jsonl").exists()]


def prerl():
    out = {}
    for arm in "ABCD":
        f = W7 / f"p15-w7-passk/passk/{arm}/calibration.json"
        if not f.exists():
            continue
        cells = [c for c in json.loads(f.read_text())["cells"] if c.get("problems")]
        n = sum(c["problems"] for c in cells)
        out[arm] = {k: sum(c[k] * c["problems"] for c in cells) / n for k in ("pass1", "pass8", "pass64")}
    return out


def saturation(spec_runs, label):
    """R1 at each boundary the set's runs all reach: the first 'stop: saturated', else the last boundary read."""
    spec = {"name": label, "arms": {a: [str(r) for r in rs] for a, rs in spec_runs.items()},
            "pairs": [["B", "A"], ["B", "C"], ["B", "D"]]}
    reached = min(max(decide.curve(r)) for rs in spec_runs.values() for r in rs)
    decisions = []
    for b in BOUNDARIES:
        if b > reached:
            break
        res = decide.r1(spec, b)
        decisions.append({"boundary": b, "outcome": res["outcome"]})
        if res["saturated"] or b == BOUNDARIES[-1]:
            return b, decisions, b == BOUNDARIES[-1] or res["saturated"]
    return (decisions[-1]["boundary"] if decisions else None), decisions, False


def at(runs, step):
    vals = [decide.curve(r).get(step) for r in runs]
    vals = [v for v in vals if v is not None]
    return statistics.fmean(vals) if vals else None


def sft():
    out = {}
    for run in sorted(W7.glob("p15-w7-s-*-lr*")):
        f = run / "run/eval.jsonl"
        if not f.exists():
            continue
        rows = [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
        first, last = rows[0], [r for r in rows if r.get("step") == 300]
        if not last:
            continue
        last = last[-1]
        out[run.name] = {"pass1_0": first["pass1"], "pass1_300": last["pass1"],
                         "d_val_mix": last["loss_val_mix"] - first["loss_val_mix"],
                         "d_val_fwe": last["loss_val_fwe"] - first["loss_val_fwe"], "kl": last.get("kl_exact")}
    return out


def track_n_signs():
    """Track N's X - B: at step 300 the Phase 1 means (seeds 0-2), at saturation W3c's finals (no D at saturation)."""
    from analysis.phase15.r5 import run_dir
    s300 = {}
    for arm in ("A", "C", "D"):
        xs = []
        for seed in (0, 1, 2):
            x = (ROOT / f"results/stage4/sweep/rl-n-s{seed}-A-lr3e-5") if arm == "A" else run_dir(seed, arm)
            xs.append(decide.curve(x)[300] - decide.curve(run_dir(seed, "B"))[300])
        s300[arm] = statistics.fmean(xs)
    g4 = json.loads((ROOT / "results/phase15/w3c/w3c_table.json").read_text())["g4"]["arms"]
    sat = {arm: g4[arm]["y_mean"] - g4["B"]["y_mean"] for arm in ("A", "C")}
    return {"300": s300, "saturation": sat}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--log", action="store_true")
    args = p.parse_args(argv)
    seed0 = {a: runs_of(a, replicates=False) for a in RL}
    table = {"prerl": prerl(), "sft": sft()}
    if all(seed0.values()):
        S0, dec0, final0 = saturation(seed0, "w7-track-s (RL seed 0)")
        table["r1_seed0"] = {"step": S0, "decisions": dec0, "final": final0}
        withrep = {a: runs_of(a) for a in RL}
        complete_rep = all(len(withrep[a]) == 3 for a in ("A", "B"))
        if complete_rep:
            S, dec, final = saturation(withrep, "w7-track-s (seed means, A24)")
            table["r1_seedmean"] = {"step": S, "decisions": dec, "final": final}
            sds = {a: statistics.stdev([decide.curve(r)[S] for r in withrep[a]]) for a in ("A", "B")}
            noise, noise_from = 2 * max(sds.values()), f"Track S RL-seed sd {sds}"
            used = withrep
        else:
            S, noise, noise_from, used = S0, 2 * TRACK_N_SD, "Track N's 0.0032 (A20; replicates not all in)", seed0
        tn = track_n_signs()
        signs = {}
        for step_name, step in (("300", 300), ("saturation", S)):
            for arm in ("A", "C", "D"):
                xb = None if step is None else (lambda x, b: None if x is None or b is None else x - b)(
                    at(used[arm], step), at(used["B"], step))
                ref = tn[step_name].get(arm)
                if xb is None:
                    verdict = "pending"
                elif abs(xb) <= noise:
                    verdict = "within noise"
                elif ref is None:
                    verdict = f"{'+' if xb > 0 else '-'} (no Track N value)"
                else:
                    verdict = "same sign as Track N" if (xb > 0) == (ref > 0) else "opposite sign to Track N"
                signs[f"{arm}-B@{step_name}"] = {"step": step, "track_s": xb, "track_n": ref, "verdict": verdict}
        table.update(saturation_step=S, noise_threshold=noise, noise_from=noise_from, signs=signs,
                     finals={a: {"runs": [r.name for r in used[a]], "pass1_300": at(used[a], 300),
                                 "pass1_sat": at(used[a], S) if S else None} for a in RL})
        ready = final0
    else:
        ready = False
        table["rl"] = {a: [r.name for r in rs] for a, rs in seed0.items()}
    mdir = W7 / "p15-w7-measure/measure"
    if mdir.exists():  # one file per model (A.json ... D.json) and interp.json
        table["measure"] = {}
        for f in sorted(mdir.glob("*.json")):
            d = json.loads(f.read_text())
            if d.get("meta", {}).get("finished"):
                table["measure"][f.stem] = {k: d.get(k) for k in ("hessian_trace", "top_eigenvalue", "entropy_ece",
                                                                   "interpolation") if d.get(k)}
    (W7 / "w7_table.json").write_text(json.dumps(table, indent=1, default=str) + "\n")
    write_md(table)
    if args.log:
        if not ready:
            raise SystemExit("W7 is logged with every RL run at its saturation step: not yet")
        decide.log("W7 sign check (A20/A24)", {"noise": table["noise_from"]}, {"signs": table["signs"],
                   "saturation_step": table["saturation_step"]}, [str(r) for rs in seed0.values() for r in rs])
    return 0


def write_md(t):
    f = lambda v, fmt=".3f": format(v, fmt) if isinstance(v, (int, float)) else "—"
    L = ["# W7: Track S at SmolLM2's real batch (1,048,576 tokens/step), main Track S config", "",
         "Source: `results/phase15/w7/w7_table.json` (`python -m analysis.phase15.w7`). Exploratory after A20.", "",
         "## Pre-RL (frozen main Track S config: add 3, sub 2, sort 7; 64 samples)", "",
         "| arm | pass@1 | pass@8 | pass@64 |", "| --- | --- | --- | --- |"]
    for a, r in t.get("prerl", {}).items():
        L.append(f"| {a}_S | {f(r['pass1'])} | {f(r['pass8'])} | {f(r['pass64'])} |")
    L += ["", "## RL (A_S 3e-5, B_S 1e-5, C_S 3e-5, D_S 3e-5; cap 1,500)", ""]
    if "finals" in t:
        r1 = t.get("r1_seedmean") or t.get("r1_seed0") or {}
        last = (r1.get("decisions") or [{}])[-1].get("outcome", "")
        read = (f"R1 (post hoc): {last} — the contrasts are read at the cap ({t['saturation_step']}) and reported as "
                "not saturated" if "not saturated" in last else f"Saturation step (R1, post hoc): {t['saturation_step']}")
        L += [f"{read}. Noise threshold: ±{f(t['noise_threshold'], '.4f')} "
              f"({t['noise_from']}).", "", "| arm | runs | pass@1 at 300 | pass@1 at saturation |", "| --- | --- | --- | --- |"]
        for a, r in t["finals"].items():
            L.append(f"| {a}_S | {len(r['runs'])} | {f(r['pass1_300'])} | {f(r['pass1_sat'])} |")
        L += ["", "| contrast | step | Track S | Track N | verdict |", "| --- | --- | --- | --- | --- |"]
        for k, s in t["signs"].items():
            L.append(f"| {k.split('@')[0]} | {s['step']} | {f(s['track_s'], '+.3f')} | {f(s['track_n'], '+.3f')} | {s['verdict']} |")
    else:
        L.append("RL runs not all in yet.")
    L += ["", "## SFT (R8 on B_S; A_S at the pick; 300 steps)", "",
          "| run | pass@1 0 → 300 | Δ val_mix | Δ val_fwe (FineWeb-Edu shard) | KL |", "| --- | --- | --- | --- | --- |"]
    for n, r in t.get("sft", {}).items():
        L.append(f"| {n} | {f(r['pass1_0'])} → {f(r['pass1_300'])} | {f(r['d_val_mix'], '+.4f')} | {f(r['d_val_fwe'], '+.4f')} | {f(r['kl'], '.4f')} |")
    (ROOT / "analysis/phase15/W7.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    raise SystemExit(main())
