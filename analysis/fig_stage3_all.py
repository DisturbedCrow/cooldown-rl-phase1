"""Pre-RL measurements of all 30 Track N models and the interpolation paths (round-2 prompt §8, after pod M).

Reads results/stage3/measures_all.json (analysis/measures_table.py). Writes stage3_measures_all and stage3_interp.
"""
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figures as base  # noqa: E402
from figures import INK, INK2, S1, S2, S3, S4, S5  # noqa: E402
from fig_stage2 import Axes, Missing, legend, nice_ticks, notes, t, write_figure  # noqa: E402

ARMS = ("A", "C", "E05", "E10", "E25", "E50", "D", "F", "Bp", "B")
LABEL = {"A": "A", "C": "C", "E05": "E05", "E10": "E10", "E25": "E25", "E50": "E50", "D": "D", "F": "F", "Bp": "B′",
         "B": "B"}
SEED_COLOR = {0: S1, 1: S2, 2: S3}


def covering_ticks(lo, hi, n=5):
    """nice_ticks widened by one step at either end until the ticks cover [lo, hi] (no clamped points)."""
    ticks = nice_ticks(lo, hi, n)
    step = ticks[1] - ticks[0] if len(ticks) > 1 else 1.0
    while ticks[0] > lo:
        ticks.insert(0, ticks[0] - step)
    while ticks[-1] < hi:
        ticks.append(ticks[-1] + step)
    return ticks


def load(results):
    p = results / "stage3" / "measures_all.json"
    if not p.exists():
        raise Missing("no measures_all.json")
    return json.loads(p.read_text())


def measures_figure(results):
    d = load(results)
    rows = {(r["seed"], r["arm"]): r for r in d["rows"]}
    panels = [("trace", "Hessian trace (val_mix)", lambda r: r.get("trace")),
              ("lambda_max", "top Hessian eigenvalue λ_max", lambda r: r.get("lambda_max")),
              ("entropy", "task-token entropy (nats)", lambda r: r.get("entropy")),
              ("dens", "density at σ = 0.1, both conditions", lambda r: (r.get("density_wide") or {}).get("0.1", {}).get("both"))]
    W, H = 1100, 980
    body = []
    for i, (key, label, get) in enumerate(panels):
        col, row = i % 2, i // 2
        left, top = 90 + col * 520, 140 + row * 360
        vals = [get(rows[(s, a)]) for s in (0, 1, 2) for a in ARMS if (s, a) in rows and get(rows[(s, a)]) is not None]
        if not vals:
            continue
        ticks = [0, 0.25, 0.5, 0.75, 1.0] if key == "dens" else covering_ticks(min(vals), max(vals), 5)
        ax = Axes(f"m{key}", (left, top, left + 440, top + 250), (-0.5, len(ARMS) - 0.5), (ticks[0], ticks[-1]))
        fmt = {"dens": lambda v: f"{v:.2f}", "trace": lambda v: f"{v:.0f}", "lambda_max": lambda v: f"{v:.1f}",
               "entropy": lambda v: f"{v:.3f}"}[key]
        ax.yaxis(ticks, fmt, label)
        for j, a in enumerate(ARMS):
            ax.body.append(t(ax.X(j), ax.bottom + 18, LABEL[a], 11, INK2, "middle"))
            for s in (0, 1, 2):
                r = rows.get((s, a))
                v = get(r) if r else None
                if v is not None:
                    ax.dot(j + (s - 1) * 0.18, v, SEED_COLOR[s], r=4)
        body += ax.body
    leg, _ = legend(24, 84, [(f"seed {s}", SEED_COLOR[s], None) for s in (0, 1, 2)])
    cap, _ = notes(["Arms left to right: A (no cooldown), C (constant LR), the cooldown-length arms E05–E50, D (merge of C's "
                    "snapshots), F (decay to 0.1×), B′ (1-sqrt), B (linear decay). Measured at the pods' settings: 8 × 16 × 1024 "
                    "val_mix tokens, 20 Hutchinson probes, 20 power iterations; Colab's C measurements agree with pod M's "
                    "(measure_consistency.json). Density at σ = 0.1 (10 draws): a draw counts when it keeps the loss within "
                    "ln(10/9) and ≥ 90% of task pass@1 (D1 amendment; σ = 0.1 is not pre-registered). At the pre-registered "
                    "σ ≤ 1e-2 every model reads 1.0."], 24, 860, width=170)
    return base.svg(W, H, leg + body + cap, "Before RL: sharpness, confidence and solution density of all 30 models",
                    "10 arms × 3 seeds")


def interp_figure(results):
    d = load(results)
    if not d.get("interpolation"):
        raise Missing("no interpolation")
    W, H = 1100, 640
    body = []
    colors = {"A->B": S4, "C->B": S5}
    allv = [v for s in d["interpolation"].values() for p in s.values() for v in p["losses"]]
    lo, hi = min(allv), max(allv)
    ticks = covering_ticks(lo, hi, 5)
    lines = []
    for c, s in enumerate(sorted(d["interpolation"], key=int)):
        left = 90 + c * 340
        ax = Axes(f"i{s}", (left, 140, left + 280, 400), (0, 1), (ticks[0], ticks[-1]))
        ax.yaxis(ticks, lambda v: f"{v:.2f}", f"val_mix loss along the line, seed {s}")
        ax.xaxis([0, 0.5, 1], lambda v: f"{v:.1f}", "α (0 = A or C, 1 = B)")
        for pair, v in d["interpolation"][s].items():
            ax.line(list(zip(v["alphas"], v["losses"])), colors[pair])
            for x, y in zip(v["alphas"], v["losses"]):
                ax.dot(x, y, colors[pair], r=3)
            lines.append(f"seed {s} {pair.replace('->', '→')}: barrier {v['barrier']:+.4f} nats, distance ‖θ_B − θ‖ "
                         f"{v['distance_l2']:.1f} ({100 * v['distance_rel']:.1f}% of ‖θ‖)")
        body += ax.body
    leg, _ = legend(24, 84, [("A → B", colors["A->B"], None), ("C → B", colors["C->B"], None)])
    cap, _ = notes(lines + ["Barrier = max over α of L(α) − the straight chord between the ends (Frankle et al. 2020); "
                            "≤ 0 means the two ends are linearly connected on these tokens."], 24, 460, width=170)
    return base.svg(W, H, leg + body + cap, "Linear interpolation between arms (Q3)", "11 points per pair, same val_mix tokens")


def figures_to_make(results):
    return [("stage3_measures_all", lambda: measures_figure(results)), ("stage3_interp", lambda: interp_figure(results))]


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
