"""Phase 1.5 figures from committed results (pure standard library: static SVG, light surface, as analysis/figures.py).

    python3 -m analysis.phase15.figures        # -> analysis/phase15/fig/*.svg

1. sft_vs_rl.svg   forgetting (Δ val_fwe) against in-distribution pass@1: SFT trajectories (W2, each arm at its R8 pick,
                   seed mean over the eval steps) and RL finals (W1, each arm at its RL pick, one dot per seed).
2. w1_forgetting_by_lr.svg   RL forgetting by arm and RL LR (W1 main task set, seed mean ± sd).
3. w3c_saturation.svg   pass@1 against RL step to 1,500 (W3c Set 1, seed means), with R1's boundaries.
Palette: the reference categorical slots (validated: scripts/validate_palette.js, light) and one blue ramp for the
ordered RL LR; every series is direct-labeled (three slots sit below 3:1 on the light surface).
"""
import json
from pathlib import Path
import statistics

from analysis.phase15 import g2 as G2

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results/phase15"
FIG = ROOT / "analysis/phase15/fig"
INK, INK2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
SLOT = ["#257de0", "#f47230", "#00b894", "#f2a600"]
LR_RAMP = {3e-6: "#84b9f3", 1e-5: "#257de0", 3e-5: "#0f4a96"}  # blue steps 250, 450, 650: light -> dark = small -> large
FONT = "font-family='Inter, Helvetica, Arial, sans-serif'"
RL_PICK = {"A": 3e-5, "B": 1e-5, "C": 3e-5, "D": 3e-5}
SFT_PICK = {"A": "1e-4", "B": "3e-5", "C": "3e-5", "D": "3e-5"}


def lr_str(v):
    """1e-05 -> 1e-5 (the report's spelling)."""
    m, e = f"{v:.0e}".split("e")
    return f"{m}e{int(e)}"


def text(x, y, s, size=12, color=INK, anchor="start", weight="normal"):
    return (f"<text x='{x:.1f}' y='{y:.1f}' {FONT} font-size='{size}' fill='{color}' text-anchor='{anchor}' "
            f"font-weight='{weight}'>{s}</text>")


def svg(w, h, body, title, subtitle):
    head = [f"<svg xmlns='http://www.w3.org/2000/svg' width='{w}' height='{h}' viewBox='0 0 {w} {h}'>",
            f"<rect width='{w}' height='{h}' fill='{SURFACE}'/>", text(24, 30, title, 16, INK, weight="600"),
            text(24, 50, subtitle, 12, INK2)]
    return "\n".join(head + body + ["</svg>"])


def read_jsonl(p):
    return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]


def ticks(lo, hi, n=4):
    step = (hi - lo) / n
    return [lo + i * step for i in range(n + 1)]


def axis_y(x0, x1, y_of, vals, fmt):
    out = []
    for v in vals:
        y = y_of(v)
        out += [f"<line x1='{x0}' y1='{y:.1f}' x2='{x1}' y2='{y:.1f}' stroke='{GRID}' stroke-width='1'/>",
                text(x0 - 6, y + 4, fmt(v), 11, INK2, "end")]
    return out


def sft_vs_rl():
    rl = [r for r in G2.rows(RES / "w1") if r.get("set") == "n" and r.get("arm") in RL_PICK
          and r.get("lr") == RL_PICK[r["arm"]] and "d_val_fwe" in r and "after_pass1" in r]
    sft = {}
    for arm, lr in SFT_PICK.items():
        curves = []
        for s in (0, 1, 2):
            f = RES / f"w2/p15-w2-n-s{s}-{arm}-lr{lr}/run/eval.jsonl"
            if f.exists():
                rows = read_jsonl(f)
                base = rows[0]["loss_val_fwe"]
                curves.append({r["step"]: (r["pass1"], r["loss_val_fwe"] - base) for r in rows})
        steps = sorted(set.intersection(*(set(c) for c in curves))) if curves else []
        sft[arm] = [(statistics.fmean(c[t][0] for c in curves), statistics.fmean(c[t][1] for c in curves)) for t in steps]
    xs = [p[0] for v in sft.values() for p in v] + [r["after_pass1"] for r in rl]
    ys = [p[1] for v in sft.values() for p in v] + [r["d_val_fwe"] for r in rl]
    xlo, xhi = 0.0, 1.0
    ylo, yhi = min(0.0, min(ys)), max(ys) * 1.1
    W, H, pw, ph, left, top = 1000, 410, 210, 240, 70, 116
    body = []
    for i, arm in enumerate(SFT_PICK):
        x0 = left + i * (pw + 30)
        x_of = lambda v, x0=x0: x0 + (v - xlo) / (xhi - xlo) * pw
        y_of = lambda v: top + ph - (v - ylo) / (yhi - ylo) * ph
        if i == 0:
            body += axis_y(x0, x0 + pw, y_of, ticks(ylo, yhi), lambda v: f"{v:.3f}")
        else:
            body += [f"<line x1='{x0}' y1='{y_of(v):.1f}' x2='{x0 + pw}' y2='{y_of(v):.1f}' stroke='{GRID}'/>"
                     for v in ticks(ylo, yhi)]
        body.append(f"<line x1='{x0}' y1='{top + ph}' x2='{x0 + pw}' y2='{top + ph}' stroke='{INK2}' stroke-width='1'/>")
        for v in (0.0, 0.5, 1.0):
            body.append(text(x_of(v), top + ph + 16, f"{v:.1f}", 11, INK2, "middle"))
        body.append(text(x0 + pw / 2, top - 12, f"{arm} (SFT LR {SFT_PICK[arm]}, RL LR {lr_str(RL_PICK[arm])})", 12, INK,
                         "middle", "600"))
        pts = sft[arm]
        if pts:
            d = " ".join(f"{'M' if k == 0 else 'L'}{x_of(px):.1f},{y_of(py):.1f}" for k, (px, py) in enumerate(pts))
            body.append(f"<path d='{d}' fill='none' stroke='{SLOT[0]}' stroke-width='2'/>")
            ex, ey = pts[-1]
            body.append(f"<circle cx='{x_of(ex):.1f}' cy='{y_of(ey):.1f}' r='4' fill='{SLOT[0]}' stroke='{SURFACE}' stroke-width='2'/>")
        for r in (r for r in rl if r["arm"] == arm):
            body.append(f"<circle cx='{x_of(r['after_pass1']):.1f}' cy='{y_of(r['d_val_fwe']):.1f}' r='5' fill='{SLOT[1]}' "
                        f"stroke='{SURFACE}' stroke-width='2'/>")
        if i == 0 and pts:
            body.append(text(x_of(pts[-1][0]) - 6, y_of(pts[-1][1]) - 10, "SFT", 11, INK, "end", "600"))
            ra = [r for r in rl if r["arm"] == arm]
            if ra:
                body.append(text(x_of(ra[0]["after_pass1"]) - 8, y_of(ra[0]["d_val_fwe"]) + 4, "RL", 11, INK, "end", "600"))
    body.append(text(left + 2 * (pw + 30) - 15, top + ph + 38, "in-distribution pass@1", 12, INK2, "middle"))
    body.append(text(18, top + ph / 2, "Δ val_fwe (nats)", 12, INK2, "middle").replace("<text ", f"<text transform='rotate(-90 18 {top + ph / 2})' "))
    body += [f"<circle cx='{left + 5}' cy='72' r='5' fill='{SLOT[0]}'/>", text(left + 15, 76, "SFT, seed mean, steps 0 → 300 (W2, R8 pick)", 11, INK2),
             f"<circle cx='{left + 305}' cy='72' r='5' fill='{SLOT[1]}'/>", text(left + 315, 76, "RL, each seed, step 300 (W1, RL pick)", 11, INK2)]
    return svg(W, H, body, "SFT vs RL: forgetting against in-distribution accuracy (81M, Track N)",
               "Δ val_fwe = held-out FineWeb-Edu loss after − before, paired on identical tokens")


def forgetting_by_lr():
    table = json.loads((RES / "w1/w1_table.json").read_text())["table"]
    arms, lrs = ["A", "B", "C", "D"], [3e-6, 1e-5, 3e-5]
    cells = {(a, lr): table.get(f"n|{a}|{lr:.0e}".replace("e-0", "e-0")) for a in arms for lr in lrs}
    vals = [c["d_val_fwe"]["mean"] + (c["d_val_fwe"]["sd"] or 0) for c in cells.values() if c]
    W, H, left, top, ph = 760, 360, 70, 80, 220
    yhi = max(vals) * 1.15
    y_of = lambda v: top + ph - max(v, 0) / yhi * ph
    body = axis_y(left, W - 30, y_of, ticks(0, yhi), lambda v: f"{v:.3f}")
    gw, bw = (W - 30 - left) / len(arms), 26
    for i, a in enumerate(arms):
        cx = left + gw * (i + 0.5)
        present = [lr for lr in lrs if cells[(a, lr)]]
        for j, lr in enumerate(present):
            c = cells[(a, lr)]["d_val_fwe"]
            x = cx + (j - (len(present) - 1) / 2) * (bw + 2) - bw / 2
            y, base = y_of(c["mean"]), top + ph
            r = min(4, (base - y) / 2)
            body.append(f"<path d='M{x:.1f},{base} V{y + r:.1f} a{r:.1f},{r:.1f} 0 0 1 {r:.1f},-{r:.1f} H{x + bw - r:.1f} "
                        f"a{r:.1f},{r:.1f} 0 0 1 {r:.1f},{r:.1f} V{base} Z' fill='{LR_RAMP[lr]}'/>")
            if c.get("sd"):
                body.append(f"<line x1='{x + bw / 2:.1f}' y1='{y_of(c['mean'] + c['sd']):.1f}' x2='{x + bw / 2:.1f}' "
                            f"y2='{y_of(max(c['mean'] - c['sd'], 0)):.1f}' stroke='{INK}' stroke-width='1.5'/>")
            body.append(text(x + bw / 2, y_of(c["mean"] + (c.get("sd") or 0)) - 5, f"{c['mean']:.4f}", 10, INK2, "middle"))
        body.append(text(cx, top + ph + 18, a + (" (pick 1e-5)" if a == "B" else " (pick 3e-5)"), 12, INK, "middle", "600"))
    for k, lr in enumerate(lrs):
        body += [f"<rect x='{W - 330 + k * 100}' y='60' width='12' height='12' rx='2' fill='{LR_RAMP[lr]}'/>",
                 text(W - 314 + k * 100, 70, f"RL LR {lr_str(lr)}", 11, INK2)]
    return svg(W, H, body, "W1: RL forgetting is mostly set by the RL LR",
               "Δ val_fwe after 300 RL steps, seed mean ± sd (3 seeds); every value far below the 0.02 G2 bound")


def w3c_saturation():
    arms = {"A": "A-lr3e-5", "B": "B-lr1e-5", "C": "C-lr3e-5"}
    means = {}
    for a, tag in arms.items():
        curves = [{r["step"]: r["pass1"] for r in read_jsonl(RES / f"w3c/rl-p15-w3c-n-s{s}-{tag}/eval.jsonl")}
                  for s in (0, 1, 2)]
        common = sorted(set.intersection(*(set(c) for c in curves)))
        means[a] = [(t, statistics.fmean(c[t] for c in curves)) for t in common]
    W, H, left, top, pw, ph = 820, 380, 70, 80, 640, 240
    ylo = 0.0
    y_of = lambda v: top + ph - (v - ylo) / (1.0 - ylo) * ph
    x_of = lambda t: left + t / 1500 * pw
    body = axis_y(left, left + pw, y_of, [0, 0.25, 0.5, 0.75, 1.0], lambda v: f"{v:.2f}")
    for b in (300, 600, 900, 1200, 1500):
        body += [f"<line x1='{x_of(b):.1f}' y1='{top}' x2='{x_of(b):.1f}' y2='{top + ph}' stroke='{GRID}' stroke-dasharray='3 3'/>",
                 text(x_of(b), top + ph + 16, str(b), 11, INK2, "middle")]
    body.append(text(left, top + ph + 16, "0", 11, INK2, "middle"))
    ends = []
    for k, (a, pts) in enumerate(means.items()):
        d = " ".join(f"{'M' if i == 0 else 'L'}{x_of(t):.1f},{y_of(v):.1f}" for i, (t, v) in enumerate(pts))
        body.append(f"<path d='{d}' fill='none' stroke='{SLOT[k]}' stroke-width='2'/>")
        ends.append((y_of(pts[-1][1]), a, pts[-1][1], SLOT[k]))
    ends.sort()
    last = -99
    for y, a, v, col in ends:  # end labels, nudged apart so they do not collide
        y = max(y, last + 14)
        last = y
        body += [f"<circle cx='{x_of(1500):.1f}' cy='{y_of(v):.1f}' r='4' fill='{col}' stroke='{SURFACE}' stroke-width='2'/>",
                 text(x_of(1500) + 10, y + 4, f"{a} {v:.3f}", 11, INK)]
    body.append(text(left + pw / 2, top + ph + 36, "RL step (R1 boundaries dashed; saturated at the 1,500 cap)", 12, INK2, "middle"))
    for k, a in enumerate(means):  # legend: the line ends sit close together
        body += [f"<line x1='{W - 330 + k * 90}' y1='66' x2='{W - 314 + k * 90}' y2='66' stroke='{SLOT[k]}' stroke-width='2'/>",
                 text(W - 308 + k * 90, 70, {"A": "A (3e-5)", "B": "B (1e-5)", "C": "C (3e-5)"}[a], 11, INK2)]
    return svg(W, H, body, "W3c: RL to saturation (pass@1, seed means of 3)",
               "A at RL LR 3e-5, B 1e-5, C 3e-5; G4 PASS: final pass@1 explained by pre-RL pass@64")


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    for name, fn in (("sft_vs_rl.svg", sft_vs_rl), ("w1_forgetting_by_lr.svg", forgetting_by_lr),
                     ("w3c_saturation.svg", w3c_saturation)):
        (FIG / name).write_text(fn())
        print("wrote", FIG / name)


if __name__ == "__main__":
    main()
