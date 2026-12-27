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
S3, S4, S5 = "#00b894", "#f2a600", "#ee7fac"  # slots 3-5
SOURCE_COLOR = {"fineweb_edu": S1, "tasks": S2, "smollm_fwe_dedup": S3, "cosmopedia_v2": S4, "finemath_4plus": S5}
SOURCE_NAME = {"fineweb_edu": "FineWeb-Edu", "tasks": "Synthetic tasks", "smollm_fwe_dedup": "FineWeb-Edu-dedup",
               "cosmopedia_v2": "Cosmopedia-v2", "finemath_4plus": "FineMath-4+"}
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


def manifest(track):
    return json.loads((RES / f"stage1/{track}-manifest.json").read_text())


def data_mix():
    """100% stacked bar per track: share of training tokens by source, with a 2px surface gap."""
    W, H, x0, x1 = 760, 300, 150, 720
    body = []
    for i, track in enumerate("NS"):
        m = manifest(track)
        train = {k.split("/")[1]: v["written"] for k, v in m["counts"].items() if k.startswith("train/")}
        total = sum(train.values())
        y = 96 + i * 92
        body.append(text(24, y + 20, f"Track {track}", 14, INK, weight="600"))
        body.append(text(24, y + 38, f"{total / 1e9:.2f}B train tokens", 12, INK2))
        x = x0
        for k, (source, tokens) in enumerate(train.items()):
            width = (x1 - x0) * tokens / total
            gap = 2 if k < len(train) - 1 else 0
            body.append(f"<rect x='{x:.1f}' y='{y}' width='{max(width - gap, 1):.1f}' height='30' "
                        f"rx='{4 if k in (0, len(train) - 1) else 0}' fill='{SOURCE_COLOR[source]}'/>")
            lx = 150 + sum(len(SOURCE_NAME[src]) * 6.2 + 62 for src in list(train)[:k])
            body.append(f"<rect x='{lx:.1f}' y='{y + 42}' width='12' height='12' rx='2' fill='{SOURCE_COLOR[source]}'/>")
            body.append(text(lx + 17, y + 52, f"{SOURCE_NAME[source]} {100 * tokens / total:.1f}%", 12, INK))
            x += width
    body.append(text(24, 290, "Shares are exact token quotas; the training reader samples shards in proportion "
                     "to their size, so these are also the sampling shares.", 11, INK2))
    return svg(W, H, body, "Stage 1 data mix per track",
               "Synthetic verifiable tasks are 7.5% of training tokens in both tracks.")


def tokenizer_stats():
    """Characters per token and tokens per document, per source (one series each, no legend)."""
    rows = []
    for track in "NS":
        for key, v in manifest(track)["counts"].items():
            if key.startswith("train/"):
                source = key.split("/")[1]
                if any(r[0] == source for r in rows):
                    continue
                rows.append((source, v["chars"] / v["tokens"], v["tokens"] / v["docs"]))
    W, H = 760, 90 + 44 * len(rows)
    xa0, xa1, xb0, xb1 = 200, 430, 470, 720
    body = [text(xa0, 84, "characters per token", 12, INK2), text(xb0, 84, "tokens per document", 12, INK2)]
    max_c, max_t = 6, max(r[2] for r in rows) * 1.15
    for i, (source, cpt, tpd) in enumerate(rows):
        y = 96 + i * 44
        body.append(text(24, y + 17, SOURCE_NAME[source], 13))
        body.append(hbar(xa0, y, (xa1 - xa0) * cpt / max_c, 22, S1))
        body.append(text(xa0 + (xa1 - xa0) * cpt / max_c + 6, y + 16, f"{cpt:.2f}", 12, INK))
        body.append(hbar(xb0, y, (xb1 - xb0) * tpd / max_t, 22, S1))
        body.append(text(xb0 + (xb1 - xb0) * tpd / max_t + 6, y + 16, f"{tpd:,.0f}", 12, INK))
    return svg(W, H, body, "Tokenizer statistics by source (SmolLM2 tokenizer)",
               "Digits tokenize one per token, so synthetic tasks are short in characters per token.")


def runpod_bench():
    """tok/s of every 4090 configuration that ran, per shape; compile vs baseline."""
    doc = json.loads((RES / "stage0/runpod-bench-rtx-4090.json").read_text())["official"]
    rows = []
    for track in ("n", "s"):
        for key, r in doc[track]["runs"].items():
            shape, mb, variant = key.split("/")
            label = ("nano " if shape == "nano_50m" else "135M ") + mb.replace("mb", "mb ")
            rows.append((label, variant, r.get("tok_per_s"), r.get("error") or r.get("skipped")))
    # Sizes where neither variant fit are listed in the caption, not drawn.
    labels = [l for l in dict.fromkeys(r[0] for r in rows) if any(r[2] for r in rows if r[0] == l)]
    dropped = [l for l in dict.fromkeys(r[0] for r in rows) if l not in labels]
    W, H, x0, x1 = 760, 150 + 40 * len(labels), 150, 700
    scale = (x1 - x0) / 200_000
    body = ticks(x0, x1, 96, H - 60, 200_000, 40_000, lambda v: f"{v / 1000:.0f}k", scale)
    for k, (name, color) in enumerate((("baseline", S2), ("compile (fused AdamW + torch.compile)", S1))):
        body.append(f"<rect x='{24 + k * 120}' y='72' width='12' height='12' rx='2' fill='{color}'/>")
        body.append(text(42 + k * 120, 82, name, 12, INK))
    for i, label in enumerate(labels):
        y = 104 + i * 40
        body.append(text(24, y + 20, label, 13))
        for j, variant in enumerate(("baseline", "compile")):
            r = next((r for r in rows if r[0] == label and r[1] == variant), None)
            yy = y + j * 16
            if r and r[2]:
                body.append(hbar(x0, yy, r[2] * scale, 13, S2 if variant == "baseline" else S1))
                body.append(text(x0 + r[2] * scale + 6, yy + 11, f"{r[2]:,.0f}", 11, INK))
            elif r:
                body.append(text(x0 + 4, yy + 11, "out of memory" if r[3] == "OOM" else "skipped (smaller size OOM)", 11, INK2))
    body.append(text(24, H - 14, "Did not fit on the 24 GB card (out of memory, or skipped after a smaller size ran out): " + ", ".join(dropped) + ".", 11, INK2))
    return svg(W, H, body, "RTX 4090 training throughput (Runpod, $0.89/h)",
               "Real training loop, random tokens, 131,072 tokens per optimizer step; median of steps 11-30.")


def track_hours():
    """GPU-hours per track at the best measured config: free Kaggle/Colab T4 (compile) vs Runpod RTX 4090."""
    t4 = json.loads((RES / "stage0/colab-t4-verify-benchmark.json").read_text())["rows"]
    t4_rate = {r["shape"]: r["tok_per_s"] for r in t4 if r.get("variant") == "compile" and r.get("tok_per_s")}
    gpu = json.loads((RES / "stage0/runpod-bench-rtx-4090.json").read_text())["official"]
    rtx = {"nano_50m": gpu["n"]["best"]["nano_50m"]["tok_per_s"], "smollm2_135m": gpu["s"]["best"]["smollm2_135m"]["tok_per_s"]}
    tracks = [("Track N (nano, 7.6B tokens)", "nano_50m", 7.6e9), ("Track S (135M, 1.0B tokens)", "smollm2_135m", 1.0e9)]
    W, H, x0, x1 = 760, 300, 230, 690
    scale = (x1 - x0) / 120
    body = ticks(x0, x1, 96, 250, 120, 20, lambda v: f"{v:.0f} h", scale)
    for k, (name, color) in enumerate((("T4, free (Kaggle/Colab)", S2), ("RTX 4090, $0.89/h", S1))):
        body.append(f"<rect x='{24 + k * 200}' y='72' width='12' height='12' rx='2' fill='{color}'/>")
        body.append(text(42 + k * 200, 82, name, 12, INK))
    for i, (label, shape, tokens) in enumerate(tracks):
        y = 108 + i * 64
        body.append(text(24, y + 22, label, 13))
        for j, (rate, color, usd) in enumerate(((t4_rate[shape], S2, 0.0), (rtx[shape], S1, 0.89))):
            hours = tokens / rate / 3600
            body.append(hbar(x0, y + j * 22, hours * scale, 18, color))
            cost = "free quota" if not usd else f"${hours * usd:.2f}"
            body.append(text(x0 + hours * scale + 6, y + j * 22 + 14, f"{hours:.1f} h · {cost}", 12, INK))
    body.append(text(24, 290, "Single-GPU hours at the best compile config of each card; excludes evaluation and startup.", 11, INK2))
    return svg(W, H, body, "Pretraining GPU-hours per track",
               "One RTX 4090 does Track N in 12 GPU-hours for $10.67, versus 84 T4-hours of free quota.")


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    for name, fn in (("stage0_throughput", throughput), ("stage0_resume_chain", resume_chain),
                     ("stage0_budget", budget), ("stage1_mix", data_mix), ("stage1_tokenizer", tokenizer_stats), ("stage0b_rtx4090", runpod_bench), ("stage0b_track_hours", track_hours)):
        (FIG / f"{name}.svg").write_text(fn())
        print(FIG / f"{name}.svg")
    import fig_stage2  # Stage 2/3 figures; each is skipped with one printed line until its logs are committed
    fig_stage2.main(FIG, RES)
    import fig_stage3  # Stage 3 summary figures (G1, dose-response, pre-RL pass@k)
    fig_stage3.main(FIG, RES)
    import fig_stage4  # pre-RL measurements (three seeds) and the Stage 4 pilot
    fig_stage4.main(FIG, RES)
    import fig_stage4_sweep  # Stage 4 wave 1: sweep curves, paired A vs B, mixed groups (skips until results exist)
    fig_stage4_sweep.main(FIG, RES)


if __name__ == "__main__":
    main()
