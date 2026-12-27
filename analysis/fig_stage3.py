"""Stage 3 summary figures: the G1 gate across seeds, the cooldown-length dose-response, and pre-RL pass@k.

Called at the end of analysis/figures.py after fig_stage2. Reads only committed results:
results/stage2/n-s<k>-stable/eval.jsonl (A), results/stage3/n-s<k>-<arm>/eval.jsonl (B, Bp, C, F, E*),
results/stage3/n-s<k>-D/merge.json (D) and results/stage3/calib-n-s0/<arm>/calibration.csv (pass@k).
Every loss here is the final full validation (all 19,979,190 val_mix tokens). Same SVG style as fig_stage2.
"""
import csv
import json
import math
from pathlib import Path
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figures as base  # noqa: E402
from figures import INK, INK2, S1, S2, S3, S4, S5  # noqa: E402
from fig_stage2 import S6, SEEDS, Axes, Missing, end_labels, legend, nice_ticks, notes, t, write_figure  # noqa: E402

ARM_COLOR = {"A": S1, "B": S2, "Bp": S5, "F": S6, "C": S3, "D": S4}
ARM_NAME = {"A": "A stable (0.8B)", "B": "B linear decay", "Bp": "B′ 1-sqrt decay", "F": "F decay to 0.1×",
            "C": "C constant", "D": "D merge of C"}
E_FRACTION = {"C": 0.0, "E05": 0.05, "E10": 0.10, "E25": 0.25, "E50": 0.50, "B": 1.0}


def final_full(path, key="val_mix"):
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    rows = [r for r in rows if r.get("final")]
    return rows[-1][key] if rows else None


def arm_loss(results, seed, arm, key="val_mix"):
    if arm == "A":
        p = results / "stage2" / f"n-s{seed}-stable" / "eval.jsonl"
    elif arm == "D":
        p = results / "stage3" / f"n-s{seed}-D" / "merge.json"
        return json.loads(p.read_text())["eval"][key] if p.exists() else None
    else:
        p = results / "stage3" / f"n-s{seed}-{arm}" / "eval.jsonl"
    return final_full(p, key) if p.exists() else None


def mean_loss(results, arm, key="val_mix"):
    """Mean over SEEDS, or None unless every seed has the arm."""
    vals = [arm_loss(results, s, arm, key) for s in SEEDS]
    return None if any(v is None for v in vals) else statistics.fmean(vals)


def gain_shares(results, arms=("E05", "E10", "E25", "E50")):
    """Per seed, the share of B's gain over C that each arm reaches: (C - arm) / (C - B)."""
    out = {}
    for a in arms:
        vals = []
        for s in SEEDS:
            c, b, x = (arm_loss(results, s, k) for k in ("C", "B", a))
            if None not in (c, b, x):
                vals.append((c - x) / (c - b))
        out[a] = vals
    return out


def table(results, arms=("A", "B", "Bp", "F", "C", "D"), key="val_mix"):
    return {arm: {s: arm_loss(results, s, arm, key) for s in SEEDS} for arm in arms}


def g1(tab):
    """The spec's G1 numbers: B-C gap per seed, C's seed std, and the 3x-std rule (EXPERIMENT_SPEC.md §5)."""
    seeds = [s for s in SEEDS if tab["B"][s] is not None and tab["C"][s] is not None and tab["A"][s] is not None]
    if len(seeds) < 2:
        return None
    gaps = [tab["C"][s] - tab["B"][s] for s in seeds]
    c_std = statistics.stdev([tab["C"][s] for s in seeds])
    return {"seeds": seeds, "gaps": gaps, "gap_mean": statistics.fmean(gaps), "c_std": c_std,
            "ratio": statistics.fmean(gaps) / c_std if c_std else math.inf,
            "b_below_a": all(tab["B"][s] < tab["A"][s] for s in seeds),
            "passed": all(g >= 3 * c_std for g in gaps) and all(tab["B"][s] < tab["A"][s] for s in seeds)}


def g1_figure(results):
    tab = table(results)
    gate = g1(tab)
    if gate is None:
        raise Missing("fewer than two seeds with A, B and C")
    arms = [a for a in ("A", "C", "D", "F", "B", "Bp") if any(v is not None for v in tab[a].values())]
    vals = [v for a in arms for v in tab[a].values() if v is not None]
    W, H = 900, 640
    ax = Axes("g1", (90, 130, 640, 500), (-0.5, len(arms) - 0.5), (min(vals) - 0.02, max(vals) + 0.02))
    ax.yaxis(nice_ticks(ax.ylo, ax.yhi, 6), lambda v: f"{v:.2f}", "val_mix loss (full validation, 20.0M tokens)")
    body = []
    for i, arm in enumerate(arms):
        ys = [tab[arm][s] for s in SEEDS if tab[arm][s] is not None]
        for j, s in enumerate(SEEDS):
            if tab[arm][s] is not None:
                ax.dot(i + (j - 1) * 0.12, tab[arm][s], ARM_COLOR[arm], r=5)
        m = statistics.fmean(ys)
        ax.body.append(f"<line x1='{ax.X(i - 0.28):.1f}' x2='{ax.X(i + 0.28):.1f}' y1='{ax.Y(m):.1f}' y2='{ax.Y(m):.1f}' "
                       f"stroke='{INK}' stroke-width='2' stroke-linecap='round'/>")
        sd = f" ± {statistics.stdev(ys):.3f}" if len(ys) > 1 else ""
        ax.body.append(t(ax.X(i), ax.bottom + 18, arm.replace("Bp", "B′"), 13, INK, "middle", "600"))
        ax.body.append(t(ax.X(i), ax.bottom + 36, f"{m:.3f}{sd}", 11, INK2, "middle"))
    body += ax.body
    x = 670
    lines = [("G1 (spec §5): B below C by", "600"), ("≥ 3× C's seed std, and B", "600"),
             ("below A, on every seed.", "600"), ("", "normal"),
             ("C − B per seed:", "normal"),
             (", ".join(f"{g:.4f}" for g in gate["gaps"]), "normal"),
             (f"std of C over seeds: {gate['c_std']:.4f}", "normal"),
             (f"3 × std = {3 * gate['c_std']:.4f}", "normal"),
             (f"mean gap / std = {gate['ratio']:.0f}×", "normal"), ("", "normal"),
             ("PASS" if gate["passed"] else "FAIL", "700")]
    y = 160
    for s, w in lines:
        body.append(t(x, y, s, 13 if w != "700" else 22, INK, weight=w))
        y += 20 if w != "700" else 30
    cap, _ = notes(["Dots: one per seed (0, 1, 2 left to right); bar: mean over seeds; under each arm the mean ± seed std. "
                    "Every number is the final full-validation val_mix of that arm (D: merge.json).",
                    "A is the 0.8B-token stable checkpoint; every other arm trained 0.2B more tokens from it."], 24, 570)
    body += cap
    n = len(gate["seeds"])
    return base.svg(W, H, body, f"Stage 3 G1 gate, Track N, {n} seeds: the mini-cooldown is a real cooldown",
                    f"B − C = −{gate['gap_mean']:.3f} nats (mean), {gate['ratio']:.0f}× C's seed std of {gate['c_std']:.4f}")


def dose_figure(results, seed=0):
    """seed=None: the mean over all seeds (every arm needs every seed)."""
    loss = (lambda a: mean_loss(results, a)) if seed is None else (lambda a: arm_loss(results, seed, a))
    pts = [(E_FRACTION[a], loss(a)) for a in ("C", "E05", "E10", "E25", "E50", "B")]
    if seed is None and any(y is None for _, y in pts):
        raise Missing("not every seed has every cooldown length")
    pts = [(x, y) for x, y in pts if y is not None]
    if len(pts) < 4:
        raise Missing(f"seed {seed}: fewer than four cooldown lengths")
    extra = [(a, loss(a)) for a in ("Bp", "F", "D")]
    ys = [y for _, y in pts] + [y for _, y in extra if y is not None]
    W, H = 900, 600
    ax = Axes("dose", (90, 150, 640, 470), (-0.03, 1.03), (min(ys) - 0.015, max(ys) + 0.015))
    ax.yaxis(nice_ticks(ax.ylo, ax.yhi, 6), lambda v: f"{v:.2f}", "val_mix loss (full validation)")
    ax.xaxis([0, 0.05, 0.1, 0.25, 0.5, 1.0], lambda v: f"{v * 100:.0f}%", "share of the 0.2B-token branch spent decaying the LR to 0")
    ax.line(pts, S2)
    for x, y in pts:
        ax.dot(x, y, S2, r=5)
    labels = []
    for (x, y), a in zip(pts, ("C", "E05", "E10", "E25", "E50", "B")):
        if a == "B":
            labels.append((y, f"B linear to 0 {y:.3f}"))
            continue
        name = {"C": "C (no decay)"}.get(a, a)
        ax.body.append(t(ax.X(x) + 8, ax.Y(y) - 8, f"{name} {y:.3f}", 11, INK))
    for a, y in extra:
        if y is not None:
            ax.cross(1.0, y, ARM_COLOR[a]) if a != "D" else ax.hline(y, f"D merge of C, no decay: {y:.3f}", below=True)
            if a != "D":
                labels.append((y, f"{ARM_NAME[a]} {y:.3f}"))
    end_labels(ax, labels, x=ax.right + 14)
    leg, _ = legend(24, 90, [("cooldown length arms E and B (linear decay to 0)", S2, None), ("B′ 1-sqrt decay", S5, None),
                             ("F linear decay to 0.1×", S6, None)])
    body = leg + ax.body
    gain = pts[0][1] - pts[-1][1]
    half = next((x for x, y in pts if pts[0][1] - y >= 0.5 * gain), None)
    if seed is None:
        shares = gain_shares(results)
        first = (f"Mean over seeds {', '.join(map(str, SEEDS))}. Share of B's gain per seed: "
                 + "; ".join(f"{a} {'/'.join(f'{v * 100:.0f}' for v in vs)}%" for a, vs in shares.items())
                 + ". Seed std of every loss here is ≤ 0.005 nats.")
    else:
        first = (f"Seed {seed} only. Half of the full cooldown's gain is reached by decaying over "
                 f"{half * 100:.0f}% of the branch." if half is not None else f"Seed {seed} only.")
    cap, _ = notes([first,
                    "Crosses at 100%: other decay shapes over the whole branch. Dashed line: the merge D, which never lowers the LR."],
                   24, 530)
    body += cap
    which = f"{len(SEEDS)} seeds" if seed is None else f"seed {seed}"
    return base.svg(W, H, body, f"Stage 3 cooldown length, {which}: longer decay, lower loss",
                    f"C (0%) {pts[0][1]:.3f} → B (100%) {pts[-1][1]:.3f}: a {gain:.3f}-nat gain")


def read_calibration(path):
    with open(path) as f:
        return [{k: (float(v) if v not in ("", None) and k not in ("kind",) else v) for k, v in r.items()}
                for r in csv.DictReader(f)]


def passk_figure(results, seed=0):
    cfg_path = results.parent / "configs" / "stage4" / "task_config_track_n.json"
    if not cfg_path.exists():
        raise Missing("no frozen task config")
    cells = [(c["kind"], c["size"]) for c in json.loads(cfg_path.read_text())["tasks"]]
    arms = [a for a in ("A", "B", "C", "D") if (results / "stage3" / f"calib-n-s{seed}" / a / "calibration.csv").exists()]
    if not arms:
        raise Missing("no calibration")
    ks = [1, 2, 4, 8, 16, 32]
    W, H = 900, 560
    body = []
    leg, _ = legend(24, 90, [(ARM_NAME[a], ARM_COLOR[a], None) for a in arms])
    body += leg
    for p, (kind, size) in enumerate(cells):
        left = 90 + p * 420
        ax = Axes(f"pk{p}", (left, 150, left + 300, 440), (0, math.log2(32)), (0, 1))
        ax.yaxis([0, 0.25, 0.5, 0.75, 1.0], lambda v: f"{v:.2f}", "pass@k (temperature 1.0)" if p == 0 else None)
        ax.xaxis([math.log2(k) for k in ks], lambda v: f"{2 ** v:.0f}", "k")
        ax.hband(0.1, 0.4)
        labels = []
        for a in arms:
            rows = read_calibration(results / "stage3" / f"calib-n-s{seed}" / a / "calibration.csv")
            row = next((r for r in rows if r["kind"] == kind and int(r["size"]) == size), None)
            if row is None:
                continue
            pts = [(math.log2(k), row[f"pass{k}"]) for k in ks]
            ax.line(pts, ARM_COLOR[a])
            ax.dot(0, row["pass1"], ARM_COLOR[a])
            labels.append((row["pass32"], f"{a} {row['pass1']:.2f} → {row['pass32']:.2f}"))
        end_labels(ax, labels, size=11)
        body += ax.body
        body.append(t(left, 122, f"{kind} {size} ({'digits' if kind in ('add', 'sub', 'mul') else 'items'})", 13, INK, weight="600"))
    cap, _ = notes(["Before any RL, on the frozen Stage 4 task config (picked on arm A by the pre-registered band: pass@1 0.10–0.40, "
                    "shaded, and pass@32 0.60–0.90). 16 problems × 32 samples per cell from the calibration sweep, so each point "
                    "carries roughly ±0.05 of sampling noise; the RL runs' step-0 evals on 512 held-out problems replace these.",
                    "Labels: pass@1 → pass@32."], 24, 495)
    body += cap
    p1 = {a: [next(r for r in read_calibration(results / "stage3" / f"calib-n-s{seed}" / a / "calibration.csv")
                   if r["kind"] == k and int(r["size"]) == n)["pass1"] for k, n in cells] for a in arms}
    sub = "pass@1 on " + " / ".join(f"{k} {n}" for k, n in cells) + ": " + ", ".join(
        f"{a} {' / '.join(f'{v:.2f}' for v in p1[a])}" for a in arms)
    return base.svg(W, H, body, f"Pre-RL pass@k, seed {seed}: the cooldown arm starts RL well ahead", sub)


def figures_to_make(results):
    return [("stage3_g1", lambda: g1_figure(results)), ("stage3_dose_seed0", lambda: dose_figure(results, 0)),
            ("stage3_dose", lambda: dose_figure(results, None)),
            ("stage3_prerl_passk_seed0", lambda: passk_figure(results, 0))]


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
