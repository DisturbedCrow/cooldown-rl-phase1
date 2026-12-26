"""Regenerate every report figure from committed logs (brief §1 rule 6).

Pure standard library: writes static SVG (light surface) to analysis/fig/.
Run: python3 analysis/figures.py
"""
import csv
import json
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FIG = ROOT / "analysis/fig"
INK, INK2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
S1, S2 = "#257de0", "#f47230"   # categorical slots 1 and 2 (reference palette, light)
FONT = "font-family='Inter, Helvetica, Arial, sans-serif'"


def text(x, y, s, size=13, color=INK, anchor="start", weight="normal"):
    return (f"<text x='{x:.1f}' y='{y:.1f}' {FONT} font-size='{size}' fill='{color}' "
            f"text-anchor='{anchor}' font-weight='{weight}'>{s}</text>")


def svg(width, height, body, title, subtitle):
    head = [f"<svg xmlns='http://www.w3.org/2000/svg' width='{width}' height='{height}' viewBox='0 0 {width} {height}'>",
            f"<rect width='{width}' height='{height}' fill='{SURFACE}'/>",
            text(24, 32, title, 17, INK, weight="600"), text(24, 54, subtitle, 13, INK2)]
    return "\n".join(head + body + ["</svg>"])


def hbar(x0, y, length, h, color):
    """Bar anchored at the baseline, 4px rounded data end."""
    r = min(4, length / 2, h / 2)
    return (f"<path d='M{x0},{y} h{length - r:.1f} a{r},{r} 0 0 1 {r},{r} v{h - 2 * r:.1f} "
            f"a{r},{r} 0 0 1 -{r},{r} h-{length - r:.1f} z' fill='{color}'/>")


def ticks(x0, x1, y0, y1, vmax, step, fmt, scale):
    out = []
    v = 0
    while v <= vmax + 1e-9:
        x = x0 + v * scale
        out.append(f"<line x1='{x:.1f}' x2='{x:.1f}' y1='{y0}' y2='{y1}' stroke='{GRID}' stroke-width='1'/>")
        out.append(text(x, y1 + 18, fmt(v), 12, INK2, "middle"))
        v += step
    return out


def throughput():
    prof = [json.loads((RES / f"stage0/{n}.json").read_text())["benchmarks"] for n in ("profile-a", "profile-a2")]
    rows = [("Nano, 50M non-embedding", "nano_50m", 25_000), ("SmolLM2-135M", "smollm2_135m", 12_000)]
    W, H, x0, x1 = 760, 320, 230, 720
    scale = (x1 - x0) / 28_000
    body = ticks(x0, x1, 80, 270, 28_000, 4_000, lambda v: f"{v / 1000:.0f}k", scale)
    for i, (label, key, target) in enumerate(rows):
        measured = statistics.mean(p[key]["tokens_per_second"] for p in prof)
        y = 100 + i * 90
        body.append(text(24, y + 22, label, 13))
        body.append(hbar(x0, y, measured * scale, 32, S1))
        body.append(text(x0, y + 52, f"{measured:,.0f} tok/s measured, {measured / target:.2f}× target", 12, INK))
        for v, name, dash in ((target, "target", "5,4"), (target / 2, "half target", "2,3")):
            tx = x0 + v * scale
            body.append(f"<line x1='{tx:.1f}' x2='{tx:.1f}' y1='{y - 8}' y2='{y + 40}' stroke='{INK}' "
                        f"stroke-width='2' stroke-dasharray='{dash}'/>")
            body.append(text(tx, y - 12, f"{name} {v / 1000:.1f}k", 11, INK2, "middle"))
    body.append(text(24, 308, "fp16 autocast + GradScaler, AdamW, seq 1024, one T4, mean of profile-a and profile-a2 "
                     "(20 timed steps each).", 11, INK2))
    return svg(W, H, body, "Training throughput on one Kaggle T4",
               "Both models run at about 0.6× the brief's target, above the half-target profiling threshold.")


def resume_chain():
    def rows(name):
        with (RES / f"stage0/{name}_train_log.csv").open() as f:
            return [(int(r["step"]), float(r["loss"])) for r in csv.DictReader(f)]
    seg1 = rows("resume-a1")
    seg2 = [r for r in rows("resume-a2") if r[0] > 30]
    W, H, x0, x1, y0, y1 = 760, 340, 70, 720, 80, 270
    lo, hi = 10.88, 10.94
    sx = (x1 - x0) / 60
    sy = (y1 - y0) / (hi - lo)
    body = []
    for v in (10.88, 10.90, 10.92, 10.94):
        y = y1 - (v - lo) * sy
        body.append(f"<line x1='{x0}' x2='{x1}' y1='{y:.1f}' y2='{y:.1f}' stroke='{GRID}'/>")
        body.append(text(x0 - 8, y + 4, f"{v:.2f}", 12, INK2, "end"))
    for s in (0, 10, 20, 30, 40, 50, 60):
        body.append(text(x0 + s * sx, y1 + 20, str(s), 12, INK2, "middle"))
    body.append(text((x0 + x1) / 2, y1 + 40, "optimizer step", 12, INK2, "middle"))
    rx = x0 + 30.5 * sx
    body.append(f"<line x1='{rx:.1f}' x2='{rx:.1f}' y1='{y0 - 10}' y2='{y1}' stroke='{INK}' stroke-width='1.5' "
                f"stroke-dasharray='4,4'/>")
    body.append(text(rx + 6, y0 - 2, "new kernel resumes from ckpt.pt at step 30", 12, INK))
    for seg, color, label in ((seg1, S1, "segment 1 (resume-a1)"), (seg2, S2, "segment 2 (resume-a2)")):
        pts = " ".join(f"{x0 + s * sx:.1f},{y1 - (l - lo) * sy:.1f}" for s, l in seg)
        body.append(f"<polyline points='{pts}' fill='none' stroke='{color}' stroke-width='2' stroke-linejoin='round'/>")
        s, l = seg[-1]
        body.append(f"<circle cx='{x0 + s * sx:.1f}' cy='{y1 - (l - lo) * sy:.1f}' r='4' fill='{color}' "
                    f"stroke='{SURFACE}' stroke-width='2'/>")
    body.append(text(x0 + 3 * sx, y1 - (seg1[2][1] - lo) * sy - 10, "segment 1 (resume-a1)", 12, INK))
    body.append(text(x0 + 59 * sx, y1 - (seg2[-1][1] - lo) * sy + 22, "segment 2 (resume-a2)", 12, INK, "end"))
    body.append(text(24, 328, "Random-token data: this tests the checkpoint/resume mechanics, not learning "
                     "(loss stays near ln 49,152 = 10.80).", 11, INK2))
    return svg(W, H, body, "Two-kernel checkpoint-resume chain on Kaggle",
               "Segment 2 continued from segment 1's checkpoint; 60/60 steps, 0 non-finite, one continuous log.")


BUDGET = [  # (block, brief GPU-h, measured-speed GPU-h); see STAGE0_REPORT.md
    ("Track N LR sweep", 1.5, 5.2), ("Track N stable, 3 seeds", 10.5, 41.7),
    ("Track N arms, 3 seeds", 27, 83), ("Track S branches", 12, 38),
]


def budget():
    W, H, x0, x1 = 760, 390, 230, 700
    scale = (x1 - x0) / 90
    body = ticks(x0, x1, 96, 346, 90, 15, lambda v: f"{v:.0f} h", scale)
    for i, (label, brief, measured) in enumerate(BUDGET):
        y = 108 + i * 60
        body.append(text(24, y + 22, label, 13))
        for j, (value, color) in enumerate(((brief, S2), (measured, S1))):
            body.append(hbar(x0, y + j * 20, value * scale, 16, color))
            body.append(text(x0 + value * scale + 6, y + j * 20 + 13, f"{value:g} h", 12, INK))
    ly = 82
    for k, (name, color) in enumerate((("brief's estimate", S2), ("at measured T4 speed", S1))):
        lx = 24 + k * 160
        body.append(f"<rect x='{lx}' y='{ly - 10}' width='12' height='12' rx='2' fill='{color}'/>")
        body.append(text(lx + 18, ly, name, 12, INK))
    return svg(W, H, body, "Pretraining budget, single-T4 GPU-hours",
               "168 h at measured speed vs 51 h in the brief; two arms per session halve the session-hours.")


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    for name, fn in (("stage0_throughput", throughput), ("stage0_resume_chain", resume_chain),
                     ("stage0_budget", budget)):
        (FIG / f"{name}.svg").write_text(fn())
        print(FIG / f"{name}.svg")


if __name__ == "__main__":
    main()
