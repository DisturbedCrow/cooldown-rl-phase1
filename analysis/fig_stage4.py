"""Pre-RL measurement figure (three seeds) and the Stage 4 pilot curves. Same SVG style as fig_stage2/fig_stage3.

Reads results/stage3/measure-n-s<k>/measure.json and results/stage4/pilot-n-s0/rl-n-s0-<arm>-lr1e-5/.
Called from analysis/figures.py after fig_stage3.
"""
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figures as base  # noqa: E402
from figures import INK, INK2  # noqa: E402
from fig_stage2 import SEEDS, Axes, Missing, legend, nice_ticks, notes, t, write_figure  # noqa: E402
from fig_stage3 import ARM_COLOR  # noqa: E402

ORDER = ("A", "C", "B")
NAME = {"A": "A no cooldown", "C": "C constant LR", "B": "B cooldown"}


def measure_values(results):
    """{metric: {arm: {seed: value}}} for the three plotted measures."""
    out = {"trace": {}, "eig": {}, "entropy": {}}
    for s in SEEDS:
        p = results / "stage3" / f"measure-n-s{s}" / "measure.json"
        if not p.exists():
            continue
        m = json.loads(p.read_text())
        for arm in ORDER:
            tr = m.get("hessian_trace", {}).get(arm, {}).get("val_mix")
            ev = m.get("top_eigenvalue", {}).get(arm, {}).get("val_mix")
            en = m.get("entropy_ece", {}).get(arm)
            if tr:
                out["trace"].setdefault(arm, {})[s] = tr["estimate"]
            if ev:
                out["eig"].setdefault(arm, {})[s] = ev["estimate"]
            if en:
                out["entropy"].setdefault(arm, {})[s] = en["mean_entropy"]
    return out


def measures_figure(results):
    vals = measure_values(results)
    if not vals["trace"].get("B") or len(vals["trace"]["B"]) < 2:
        raise Missing("fewer than two seeds measured")
    W, H = 1000, 560
    panels = [("trace", "Hessian trace tr(H)", lambda v: f"{v:.0f}"), ("eig", "top eigenvalue λ_max", lambda v: f"{v:.1f}"),
              ("entropy", "task-token entropy (nats)", lambda v: f"{v:.3f}")]
    body = []
    for i, (key, label, fmt) in enumerate(panels):
        left = 80 + i * 315
        ys = [v for arm in vals[key].values() for v in arm.values()]
        lo, hi = min(ys), max(ys)
        pad = (hi - lo) * 0.15 or abs(hi) * 0.1
        lo = 0 if key == "entropy" else lo - pad
        ax = Axes(f"m{key}", (left, 130, left + 230, 430), (-0.6, 2.6), (lo, hi + pad))
        ax.yaxis(nice_ticks(ax.ylo, ax.yhi, 5), fmt, label)
        for j, arm in enumerate(ORDER):
            ax.body.append(t(ax.X(j), ax.bottom + 18, arm, 12, INK2, "middle"))
            for s, v in sorted(vals[key].get(arm, {}).items()):
                ax.dot(j + (s - 1) * 0.18, v, ARM_COLOR[arm], r=5)
            if not vals[key].get(arm):
                ax.body.append(t(ax.X(j), ax.bottom - 8, "not measured", 10, INK2, "middle"))
        body += ax.body
    leg, _ = legend(24, 84, [(NAME[a], ARM_COLOR[a], None) for a in ORDER])
    tr = vals["trace"]
    ratio = [tr["B"][s] / tr["A"][s] - 1 for s in SEEDS if s in tr["B"] and s in tr["A"]]
    cap, _ = notes([
        "Dots: seeds 0, 1, 2 left to right. Trace: 20 Hutchinson probes (standard error 3–7); λ_max: 20 power iterations; "
        "both on the same 131k val_mix tokens. Entropy: 2,000 held-out task solutions, teacher-forced.",
        "C was measured only for its trace on seeds 0 and 2 (the measurement step was capped at 3 minutes per model). "
        "B′, F, D and E05–E50 are not measured yet."], 24, 490, width=150)
    body = leg + body + cap
    return base.svg(W, H, body, "Pre-RL: the cooldown model is sharper and more confident, on every seed",
                    "B's Hessian trace vs A: " + " / ".join(f"+{r * 100:.0f}%" for r in ratio) + " (seeds 0 / 1 / 2)")


def pilot_figure(results):
    base_dir = results / "stage4" / "pilot-n-s0"
    runs = {a: base_dir / f"rl-n-s0-{a}-lr1e-5" for a in ("A", "B")}
    if not all((d / "steps.jsonl").exists() for d in runs.values()):
        raise Missing("no pilot logs")
    steps = {a: [json.loads(x) for x in (d / "steps.jsonl").read_text().splitlines() if x.strip()] for a, d in runs.items()}
    evals = {a: [json.loads(x) for x in (d / "eval.jsonl").read_text().splitlines() if x.strip()] for a, d in runs.items()}
    W, H = 1000, 560
    body = []
    ax = Axes("ptrain", (80, 130, 470, 430), (0, 50), (0, 1))
    ax.yaxis([0, 0.2, 0.4, 0.6, 0.8, 1.0], lambda v: f"{v:.1f}", "fraction of the step's 512 samples correct")
    ax.xaxis([0, 10, 20, 30, 40, 50], lambda v: f"{v:.0f}", "GRPO step")
    for a in ("A", "B"):
        ax.line([(s["step"], s["correct_frac"]) for s in steps[a]], ARM_COLOR[a])
    body += ax.body
    ax2 = Axes("peval", (580, 130, 900, 430), (-3, 28), (0, 1))
    ax2.yaxis([0, 0.2, 0.4, 0.6, 0.8, 1.0], lambda v: f"{v:.1f}", "held-out pass@1 (512 problems)")
    ax2.xaxis([0, 25], lambda v: f"{v:.0f}", "GRPO step")
    for a in ("A", "B"):
        pts = [(e["step"], e["pass1"]) for e in evals[a]]
        g = [(e["step"], e["pass1_greedy"]) for e in evals[a]]
        ax2.line(pts, ARM_COLOR[a])
        ax2.line(g, ARM_COLOR[a], dash="5,4")
        for x, y in pts:
            ax2.dot(x, y, ARM_COLOR[a], r=5)
            ax2.body.append(t(ax2.X(x) + (8 if x else -8), ax2.Y(y) - 8, f"{y:.3f}", 11, INK, "start" if x else "end"))
    body += ax2.body
    leg, _ = legend(24, 84, [("A no cooldown", ARM_COLOR["A"], None), ("B cooldown", ARM_COLOR["B"], None),
                             ("greedy pass@1 (right)", INK2, "5,4")])
    cap, _ = notes([
        "Pilot only: seed 0, RL LR 1e-5, 15 minutes (A 49 steps, B 48), 0 skipped steps, 14.8 s per step on a T4 with vLLM. "
        "Not a result: one LR, one seed, 25 of 300 steps.",
        "Right: solid = pass@1 at T = 1.0 (8 samples per problem), dashed = greedy. Left: the training rollouts of each "
        "step (64 prompts × 8 samples)."], 24, 490, width=150)
    body = leg + body + cap
    a0, a1 = evals["A"][0]["pass1"], evals["A"][-1]["pass1"]
    b0, b1 = evals["B"][0]["pass1"], evals["B"][-1]["pass1"]
    return base.svg(W, H, body, "Stage 4 pilot: GRPO runs end to end on Kaggle T4s",
                    f"pass@1, step 0 → 25: A {a0:.3f} → {a1:.3f} (+{a1 - a0:.3f}), B {b0:.3f} → {b1:.3f} (+{b1 - b0:.3f})")


def figures_to_make(results):
    return [("stage3_prerl_measures", lambda: measures_figure(results)), ("stage4_pilot", lambda: pilot_figure(results))]


def main(fig_dir=None, results=None, out=print):
    fig_dir, results = Path(fig_dir or base.FIG), Path(results or base.RES)
    written = []
    for name, make in figures_to_make(results):
        try:
            doc = make()
        except Missing as why:
            out(f"skip {name}: {why}")
            continue
        for path in write_figure(doc, fig_dir / name):
            out(path)
            written.append(path)
    return written


if __name__ == "__main__":
    main()
