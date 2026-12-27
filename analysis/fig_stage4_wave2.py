"""Stage 4 after wave 2: H2 (final pass@1 per arm), H6 (dose) and H3 (Δ vs starting Hessian trace) figures.

    python analysis/fig_stage4_wave2.py   # reads results/stage4/wave2_table.json (analysis/stage4_wave2.py), writes
                                          # analysis/fig/stage4_h2_final.{svg,png}, stage4_dose.*, stage4_h3_trace.*
"""
import json
import math
from pathlib import Path
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figures as base  # noqa: E402
from figures import INK, INK2  # noqa: E402
from fig_stage2 import Axes, Missing, legend, nice_ticks, notes, t, write_figure  # noqa: E402
from fig_stage3 import ARM_COLOR  # noqa: E402

ARMS = ("A", "B", "Bp", "F", "C", "D", "E05", "E10", "E25", "E50")
ARM_LABEL = {"Bp": "B′"}
E_FRACTION = {"C": 0.0, "E05": 0.05, "E10": 0.10, "E25": 0.25, "E50": 0.50, "B": 1.0}
LRS = ("3e-05", "1e-05")
PICK = {"A": "3e-05", "B": "1e-05"}


def color(arm):
    return ARM_COLOR.get(arm, INK2)


def load(results):
    p = results / "stage4/wave2_table.json"
    if not p.exists():
        raise Missing("no wave2_table.json (run analysis/stage4_wave2.py)")
    return json.loads(p.read_text())


def finals(rep, arm, lr):
    v = rep["arms"].get(f"{arm}@{lr}")
    return {} if not v else {int(s): x for s, x in v["final"].items() if x is not None}


def h2_figure(rep):
    W, H = 1180, 640
    body = []
    allv = [x for a in ARMS for lr in LRS for x in finals(rep, a, lr).values()]
    if not allv:
        raise Missing("no counted runs")
    lo, hi = min(allv) - 0.02, max(allv) + 0.02
    for c, lr in enumerate(LRS):
        left = 90 + c * 560
        ax = Axes(f"h2{c}", (left, 140, left + 500, 470), (-0.6, len(ARMS) - 0.4), (lo, hi))
        ax.yaxis(nice_ticks(lo, hi, 6), lambda v: f"{v:.2f}", f"final pass@1 after RL (step 300), RL LR {lr.replace('e-0', 'e-')}")
        for i, arm in enumerate(ARMS):
            fs = finals(rep, arm, lr)
            body_x = ax.X(i)
            ax.body.append(t(body_x, ax.bottom + 18, ARM_LABEL.get(arm, arm) + ("*" if PICK.get(arm) == lr else ""), 12,
                             INK, "middle"))
            if not fs:
                continue
            m = statistics.fmean(fs.values())
            ax.body.append(f"<line x1='{body_x - 14:.1f}' x2='{body_x + 14:.1f}' y1='{ax.Y(m):.1f}' y2='{ax.Y(m):.1f}' "
                           f"stroke='{INK}' stroke-width='2'/>")
            for s, x in fs.items():
                ax.dot(i + (s - 1) * 0.16, x, color(arm), r=5)
            ax.body.append(t(body_x, ax.bottom + 34, f"n={len(fs)}", 10, INK2, "middle"))
        body += ax.body
    cap, _ = notes(["Dots: one per seed (0, 1, 2 left to right); black bar: mean over the counted seeds (n under each arm). "
                    "* marks the arm's pre-registered pick (A 3e-5, B 1e-5); C, D, B′, F and E ran at both picks. "
                    "pass@1: 8 samples at T = 1 on 512 held-out problems (mul 3 + sort 8). H2 asks whether B ends below A, C "
                    "or D (EXPERIMENT_SPEC.md §7); the paired-by-seed numbers are in results/stage4/wave2_table.json."],
                   24, 540, width=180)
    body += cap
    n = rep["track_n_main_counted"]
    return base.svg(W, H, body, "Stage 4, Track N: final pass@1 after RL, every arm", f"{n} counted runs")


def dose_figure(rep):
    W, H = 1180, 620
    body = []
    pts_all = []
    for c, lr in enumerate(LRS):
        for arm in E_FRACTION:
            pts_all += list(finals(rep, arm, lr).values())
    if not pts_all:
        raise Missing("no dose runs")
    lo, hi = min(pts_all) - 0.02, max(pts_all) + 0.02
    for c, lr in enumerate(LRS):
        left = 90 + c * 560
        ax = Axes(f"dose{c}", (left, 140, left + 500, 450), (-0.03, 1.03), (lo, hi))
        ax.yaxis(nice_ticks(lo, hi, 6), lambda v: f"{v:.2f}", f"final pass@1 after RL, RL LR {lr.replace('e-0', 'e-')}")
        ax.xaxis([0, 0.05, 0.1, 0.25, 0.5, 1.0], lambda v: f"{v * 100:.0f}%", "share of the 0.2B-token branch spent decaying the LR")
        for s in (0, 1, 2):
            line = [(E_FRACTION[a], finals(rep, a, lr).get(s)) for a in E_FRACTION]
            ax.line([(x, y) for x, y in line if y is not None], INK2, width=1.5, dash="4,4")
        means = []
        for a in E_FRACTION:
            fs = finals(rep, a, lr)
            if len(fs) == 3:
                means.append((E_FRACTION[a], statistics.fmean(fs.values())))
        ax.line(means, color("B"), width=3)
        for x, y in means:
            ax.dot(x, y, color("B"), r=5)
        d = rep["h6"].get(lr, {})
        rho = d.get("spearman_mean")
        ax.body.append(t(left, 108, f"Spearman ρ (seed means) = {rho:+.2f}" if rho is not None else
                         "Spearman ρ: needs ≥ 4 complete lengths", 12, INK))
        body += ax.body
    leg, _ = legend(24, 84, [("mean over 3 seeds", color("B"), None), ("one seed", INK2, "4,4")])
    cap, _ = notes(["C = 0% (constant LR), E05–E50 = cooldown over the last 5–50% of the branch, B = 100% (linear decay). "
                    "H6 (EXPERIMENT_SPEC.md §7): a monotone trend of final pass@1 after RL against cooldown length. A mean "
                    "point is drawn only when all three seeds of that length are counted."], 24, 520, width=180)
    return base.svg(W, H, leg + body + cap, "Stage 4, Track N: RL outcome against cooldown length (H6)", "")


def h3_figure(rep, results):
    rows = json.loads((results / "stage3/measures_all.json").read_text())["rows"]
    trace = {(r["arm"], r["seed"]): r.get("trace") for r in rows}
    W, H = 1180, 620
    body = []
    pts = {lr: [] for lr in LRS}
    for lr in LRS:
        for arm in ARMS:
            v = rep["arms"].get(f"{arm}@{lr}")
            if not v:
                continue
            for s, dl in v["delta"].items():
                tr = trace.get((arm, int(s)))
                if dl is not None and tr is not None:
                    pts[lr].append((tr, dl, arm))
    allp = [p for v in pts.values() for p in v]
    if len(allp) < 3:
        raise Missing("too few (Δ, trace) points")
    xlo, xhi = min(p[0] for p in allp), max(p[0] for p in allp)
    ylo, yhi = min(p[1] for p in allp), max(p[1] for p in allp)
    xpad, ypad = (xhi - xlo) * 0.06 or 1, (yhi - ylo) * 0.08 or 0.01
    for c, lr in enumerate(LRS):
        left = 90 + c * 560
        ax = Axes(f"h3{c}", (left, 140, left + 500, 450), (xlo - xpad, xhi + xpad), (ylo - ypad, yhi + ypad))
        ax.yaxis(nice_ticks(ylo - ypad, yhi + ypad, 6), lambda v: f"{v:+.2f}", f"Δ pass@1 (step 300 − step 0), RL LR {lr.replace('e-0', 'e-')}")
        ax.xaxis(nice_ticks(xlo - xpad, xhi + xpad, 6), lambda v: f"{v:.0f}", "Hessian trace before RL (Stage 3, val_mix)")
        for x, y, arm in pts[lr]:
            ax.dot(x, y, color(arm), r=5)
        rho = (rep["h3"].get(lr) or {}).get("trace")
        ax.body.append(t(left, 108, f"Spearman ρ(Δ, trace) = {rho:+.2f}, n = {len(pts[lr])}" if rho is not None else "", 12, INK))
        body += ax.body
    items = [(ARM_LABEL.get(a, a), color(a), None) for a in ("A", "B", "Bp", "F", "C", "D")] + [("E05–E50", INK2, None)]
    leg, _ = legend(24, 84, items, max_x=1100)
    cap, _ = notes(["One dot per arm × seed. H3 (EXPERIMENT_SPEC.md §7): does Δ track starting flatness? Other flatness "
                    "measures (λ_max, entropy, solution density) are in wave2_table.json under h3."], 24, 520, width=180)
    return base.svg(W, H, leg + body + cap, "Stage 4, Track N: RL gain against starting sharpness (H3)", "")


def main(fig_dir=None, results=None, out=print):
    fig_dir, results = Path(fig_dir or base.FIG), Path(results or base.RES)
    rep = load(results)
    written = []
    for name, make in (("stage4_h2_final", lambda: h2_figure(rep)), ("stage4_dose", lambda: dose_figure(rep)),
                       ("stage4_h3_trace", lambda: h3_figure(rep, results))):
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
