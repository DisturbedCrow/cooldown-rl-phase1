"""R5 (PREREG R5, A3.6, A6.3): paired TOST at +-0.02 on 6 pretraining seeds, computed once after W6.

    python -m analysis.phase15.r5 [--log]

C - B at Set 1's saturation step (R1: 1,500; results/phase15/w3c/w3c_table.json), D - B at step 300 (A6.1: D was
dropped from W3c). Seeds 0-2: B and C from the W3c re-runs (one platform), D from Phase 1's wave-2 runs; seeds 3-5:
W6. R7 passed (G6), so the CIs are the paired ones (no pooled variance). --log writes both rows to
results/phase15/decisions.jsonl, and only with all 6 seeds present (R5 has no interim verdict).
Writes results/phase15/r5/r5_table.json and analysis/phase15/R5.md.
"""
import argparse
import json
from pathlib import Path

from analysis.phase15 import decide

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results"
SEEDS = range(6)


def run_dir(seed, arm):
    lr = {"B": "1e-5", "C": "3e-5", "D": "3e-5"}[arm]
    if seed <= 2:
        if arm == "D":
            return RES / f"stage4/wave2/rl-n-s{seed}-D-lr{lr}"
        return RES / f"phase15/w3c/rl-p15-w3c-n-s{seed}-{arm}-lr{lr}"
    return RES / f"phase15/w6/rl-p15-w6-n-s{seed}-{arm}-lr{lr}"


def saturation_step():
    table = json.loads((RES / "phase15/w3c/w3c_table.json").read_text())
    step = table.get("g4", {}).get("saturation_step")  # R1's stop step, as G4 read it (12:20 decision)
    if step is None:
        raise SystemExit("w3c_table.json has no saturation_step")
    return int(step)


def available(arm, step):
    """Seeds whose run of this arm and B both reach `step`."""
    ok = []
    for s in SEEDS:
        x, b = run_dir(s, arm), run_dir(s, "B")
        try:
            if step in decide.curve(x) and step in decide.curve(b):
                ok.append(s)
        except (FileNotFoundError, ValueError, KeyError):
            pass
    return ok


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--log", action="store_true")
    args = p.parse_args(argv)
    sat = saturation_step()
    rows = {}
    for arm, step in (("C", sat), ("D", 300)):
        seeds = available(arm, step)
        xs, bs = [str(run_dir(s, arm)) for s in seeds], [str(run_dir(s, "B")) for s in seeds]
        res = decide.r5(xs, bs, step) if seeds else {"n": 0, "outcome": "no seeds yet"}
        rows[f"{arm}-B"] = {"seeds": seeds, "runs_x": xs, "runs_b": bs, **res}
    out = RES / "phase15/r5"
    out.mkdir(parents=True, exist_ok=True)
    (out / "r5_table.json").write_text(json.dumps(rows, indent=1) + "\n")
    lines = ["# R5: equivalence on 6 pretraining seeds (paired TOST, margin ±0.02)", "",
             f"C − B at Set 1's saturation step ({sat}); D − B at step 300 (A6.1). Source: "
             "`results/phase15/r5/r5_table.json` (`python -m analysis.phase15.r5`).", "",
             "Seeds 0–2 pair W3c's B (Azure T4) with Phase 1's D (wave 2) for D − B: two platforms, whose hardware "
             "difference G6 measured at ≤ 0.003. R7 passed, so the CIs are the paired ones.", "",
             "| contrast | step | n | per-seed differences | mean | sd | 90% CI | outcome |",
             "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for name, r in rows.items():
        if not r.get("n"):
            lines.append(f"| {name} | — | 0 | — | — | — | — | {r['outcome']} |")
            continue
        per = ", ".join(f"s{s} {d:+.3f}" for s, d in zip(r["seeds"], r["per_seed"]))
        sd = f"{r['sd']:.4f}" if r["n"] > 1 else "—"
        ci = f"[{r['ci90'][0]:+.4f}, {r['ci90'][1]:+.4f}]" if r["n"] > 1 else "—"
        lines.append(f"| {name} | {r['step']} | {r['n']} | {per} | {r['mean']:+.4f} | {sd} | {ci} | {r['outcome']} |")
    lines += ["", "## The six-seed table", "",
              f"pass@1 on the 512 held-out problems (8 samples each); pre-RL pass@64 from `results/stage3/passk-colab` "
              f"(512 problems × 64 samples). Seeds 0–2: W3c (B, C) and Phase 1 wave 2 (D); seeds 3–5: W6.", "",
              f"| seed | pre-RL pass@64 B | C | D | B at 300 | D at 300 | B at {sat} | C at {sat} |",
              "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for sd in SEEDS:
        def c(arm, step):
            try:
                return decide.curve(run_dir(sd, arm)).get(step)
            except FileNotFoundError:
                return None
        def p64(arm):
            f = RES / f"stage3/passk-colab/n-s{sd}-{arm}/calibration.json"
            if not f.exists():
                return None
            cells = [x for x in json.loads(f.read_text())["cells"] if x.get("problems")]
            n = sum(x["problems"] for x in cells)
            return sum(x["pass64"] * x["problems"] for x in cells) / n
        g = lambda v: f"{v:.3f}" if v is not None else "—"
        lines.append(f"| {sd} | {g(p64('B'))} | {g(p64('C'))} | {g(p64('D'))} | {g(c('B', 300))} | {g(c('D', 300))} "
                     f"| {g(c('B', sat))} | {g(c('C', sat))} |")
    (ROOT / "analysis/phase15/R5.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    if args.log:
        if any(r.get("n") != 6 for r in rows.values()):
            raise SystemExit("R5 is logged once, with all 6 seeds: not yet")
        for name, r in rows.items():
            decide.log(f"R5 ({name})", {"step": r["step"], "seeds": r["seeds"]}, r, r["runs_x"] + r["runs_b"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
