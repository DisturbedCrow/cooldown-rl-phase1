"""Live view of one GRPO run: one table on stdout and SVG figures vs step.

    python -m rl.monitor_rl RUN_DIR --fig-dir FIG_DIR [--watch SECONDS] [--last N]

Reads RUN_DIR/steps.jsonl, eval.jsonl and config.json from a local folder
(download a kernel's output first). The table has step, reward mean ± std,
token entropy, KL(π_t‖π_0), response length, repetition rate, max-length
fraction, eval pass@1 (greedy and T = 1), and seconds per step split into
generate / train / sync. Figures written to FIG_DIR: reward.svg, entropy.svg,
length.svg, repetition.svg and eval.svg. ``--watch`` redraws every N seconds.

Every figure names the run's backend and learning rate. A run whose generator
is a stub (the CPU tests) is titled "STUB GENERATOR - not an experimental
result"; a few-shot run is marked EXPLORATORY. Pure standard library: static
SVG on a light surface, like analysis/figures.py.
"""
import argparse
import json
import math
from pathlib import Path
import time

INK, INK2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
S1, S2, S3 = "#257de0", "#f47230", "#00b894"
FONT = "font-family='Inter, Helvetica, Arial, sans-serif'"
# (header, steps.jsonl key, width, decimals); key None is the reward mean ± std column.
COLUMNS = [("step", "step", 5, 0), ("reward", None, 13, 3), ("entropy", "entropy", 8, 3), ("KL", "kl", 8, 4),
           ("len", "response_len", 6, 1), ("rep", "repetition_rate", 5, 2), ("maxlen", "max_len_frac", 6, 2),
           ("p@1 greedy", "eval_pass1_greedy", 10, 3), ("p@1 T1", "eval_pass1", 7, 3), ("gen s", "gen_s", 7, 1),
           ("train s", "train_s", 7, 1), ("sync s", "sync_s", 6, 2)]


def read_jsonl(path):
    path = Path(path)
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()] if path.exists() else []


def load_run(run_dir):
    run_dir = Path(run_dir)
    cfg_path = run_dir / "config.json"
    cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
    return cfg, read_jsonl(run_dir / "steps.jsonl"), read_jsonl(run_dir / "eval.jsonl")


def is_stub(cfg):
    return "stub" in str(cfg.get("backend", "")).lower()


def run_title(cfg, run_dir):
    if is_stub(cfg):
        return f"STUB GENERATOR - not an experimental result ({Path(run_dir).name})"
    tags = [Path(run_dir).name, f"backend {cfg.get('backend')}", f"lr {cfg.get('lr')}"]
    if cfg.get("label"):
        tags.append(cfg["label"])
    if (cfg.get("run") or {}).get("exploratory"):
        tags.insert(0, "EXPLORATORY")
    return " | ".join(str(t) for t in tags)


def _cell(row, key, width, decimals):
    if key is None:
        mean, std = row.get("reward_mean"), row.get("reward_std")
        text = "-" if mean is None else f"{mean:.{decimals}f}±{std:.{decimals}f}"
    else:
        value = row.get(key)
        text = "-" if value is None else str(value) if isinstance(value, int) else f"{value:.{decimals}f}"
    return text.rjust(width)


def table(cfg, steps, evals, run_dir, last=None):
    """The run's table as text: one row per step, plus a step-0 row when the step-0 eval exists."""
    by_step = {e["step"]: e for e in evals}
    rows = []
    if 0 in by_step:
        rows.append({"step": 0, "eval_pass1_greedy": by_step[0]["pass1_greedy"], "eval_pass1": by_step[0]["pass1"]})
    rows += steps
    if last:
        rows = rows[-last:]
    lines = [run_title(cfg, run_dir), " ".join(name.rjust(width) for name, _, width, _ in COLUMNS)]
    lines += [" ".join(_cell(r, key, width, decimals) for _, key, width, decimals in COLUMNS) for r in rows]
    return "\n".join(lines)


def _esc(s):
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _text(x, y, s, size=13, color=INK, anchor="start", weight="normal"):
    return (f"<text x='{x:.1f}' y='{y:.1f}' {FONT} font-size='{size}' fill='{color}' "
            f"text-anchor='{anchor}' font-weight='{weight}'>{_esc(s)}</text>")


def _nice_ticks(lo, hi, count=5):
    if hi <= lo:
        hi = lo + (abs(lo) or 1.0)
    raw = (hi - lo) / count
    mag = 10 ** math.floor(math.log10(raw))
    step = next(m * mag for m in (1, 2, 5, 10) if m * mag >= raw)
    start = math.floor(lo / step) * step
    ticks, v = [], start
    while v <= hi + step * 1e-9:
        ticks.append(round(v, 12))
        v += step
    if ticks[-1] < hi:
        ticks.append(ticks[-1] + step)
    return ticks


def line_chart(path, title, subtitle, y_label, series, band=None):
    """series: [(label, xs, ys, color)]; band: (xs, lows, highs, color) drawn under the lines. None values skipped."""
    W, H, x0, x1, y0, y1 = 760, 380, 72, 600, 84, 330
    points = [(x, y) for _, xs, ys, _ in series for x, y in zip(xs, ys) if y is not None]
    if band:
        points += [(x, v) for x, lo, hi in zip(*band[:3]) for v in (lo, hi) if v is not None]
    body = [f"<svg xmlns='http://www.w3.org/2000/svg' width='{W}' height='{H}' viewBox='0 0 {W} {H}'>",
            f"<rect width='{W}' height='{H}' fill='{SURFACE}'/>", _text(24, 32, title, 15, INK, weight="600"),
            _text(24, 54, subtitle, 12, INK2)]
    if not points:
        body.append(_text(x0, (y0 + y1) / 2, "no data yet", 13, INK2))
        Path(path).write_text("\n".join(body + ["</svg>"]) + "\n")
        return
    xmin, xmax = min(p[0] for p in points), max(p[0] for p in points)
    xmax = xmax if xmax > xmin else xmin + 1
    yt = _nice_ticks(min(p[1] for p in points), max(p[1] for p in points))
    ymin, ymax = yt[0], yt[-1]

    def sx(x):
        return x0 + (x - xmin) / (xmax - xmin) * (x1 - x0)

    def sy(y):
        return y1 - (y - ymin) / (ymax - ymin) * (y1 - y0)

    for v in yt:
        body.append(f"<line x1='{x0}' x2='{x1}' y1='{sy(v):.1f}' y2='{sy(v):.1f}' stroke='{GRID}'/>")
        body.append(_text(x0 - 8, sy(v) + 4, f"{v:g}", 11, INK2, "end"))
    for v in _nice_ticks(xmin, xmax):
        if xmin <= v <= xmax:
            body.append(_text(sx(v), y1 + 18, f"{v:g}", 11, INK2, "middle"))
    body.append(_text((x0 + x1) / 2, y1 + 38, "RL step", 12, INK2, "middle"))
    body.append(_text(18, (y0 + y1) / 2, y_label, 12, INK2, "middle").replace(
        "<text ", f"<text transform='rotate(-90 18 {(y0 + y1) / 2:.1f})' ", 1))
    if band:
        xs, lows, highs, color = band
        keep = [(x, lo, hi) for x, lo, hi in zip(xs, lows, highs) if lo is not None and hi is not None]
        if keep:
            d = " ".join(f"{'M' if i == 0 else 'L'}{sx(x):.1f},{sy(hi):.1f}" for i, (x, _, hi) in enumerate(keep))
            d += " " + " ".join(f"L{sx(x):.1f},{sy(lo):.1f}" for x, lo, _ in reversed(keep)) + " Z"
            body.append(f"<path d='{d}' fill='{color}' fill-opacity='0.15' stroke='none'/>")
    for i, (label, xs, ys, color) in enumerate(series):
        keep = [(x, y) for x, y in zip(xs, ys) if y is not None]
        if not keep:
            continue
        d = " ".join(f"{'M' if j == 0 else 'L'}{sx(x):.1f},{sy(y):.1f}" for j, (x, y) in enumerate(keep))
        body.append(f"<path d='{d}' fill='none' stroke='{color}' stroke-width='2'/>")
        if len(keep) <= 40:
            body += [f"<circle cx='{sx(x):.1f}' cy='{sy(y):.1f}' r='2.5' fill='{color}'/>" for x, y in keep]
        body.append(f"<line x1='{x1 + 20}' x2='{x1 + 36}' y1='{y0 + 8 + 20 * i}' y2='{y0 + 8 + 20 * i}' "
                    f"stroke='{color}' stroke-width='2'/>")
        body.append(_text(x1 + 42, y0 + 12 + 20 * i, label, 12, INK))
    Path(path).write_text("\n".join(body + ["</svg>"]) + "\n")


def figures(cfg, steps, evals, run_dir, fig_dir):
    fig_dir = Path(fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    title = run_title(cfg, run_dir)
    xs = [r["step"] for r in steps]

    def col(key):
        return [r.get(key) for r in steps]

    mean, std = col("reward_mean"), col("reward_std")
    band = (xs, [m - s if m is not None and s is not None else None for m, s in zip(mean, std)],
            [m + s if m is not None and s is not None else None for m, s in zip(mean, std)], S1)
    line_chart(fig_dir / "reward.svg", title, "Rollout reward per step (band: ± std over the step's rollouts)",
               "reward", [("mean reward", xs, mean, S1), ("fraction correct", xs, col("correct_frac"), S2)], band)
    line_chart(fig_dir / "entropy.svg", title, "Token entropy of the rollouts (nats, full distribution at T = 1)",
               "entropy", [("entropy", xs, col("entropy"), S1)])
    line_chart(fig_dir / "length.svg", title, "Response length (tokens, EOS included)", "tokens",
               [("mean length", xs, col("response_len"), S1)])
    line_chart(fig_dir / "repetition.svg", title,
               "Fraction of rollouts with a 4-gram repeated >= 3 times, and fraction hitting max length",
               "fraction", [("repetition rate", xs, col("repetition_rate"), S1),
                            ("max-length fraction", xs, col("max_len_frac"), S2)])
    ex = [e["step"] for e in evals]
    line_chart(fig_dir / "eval.svg", title, "Held-out test problems: pass@1 greedy, pass@1 and pass@8 at T = 1",
               "pass rate", [("pass@1 greedy", ex, [e.get("pass1_greedy") for e in evals], S1),
                             ("pass@1 T=1", ex, [e.get("pass1") for e in evals], S2),
                             ("pass@8 T=1", ex, [e.get("pass8") for e in evals], S3)])


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("run_dir")
    p.add_argument("--fig-dir", required=True)
    p.add_argument("--watch", type=float, help="redraw every this many seconds until interrupted")
    p.add_argument("--last", type=int, help="print only the last N rows")
    args = p.parse_args(argv)
    while True:
        cfg, steps, evals = load_run(args.run_dir)
        print(table(cfg, steps, evals, args.run_dir, args.last), flush=True)
        figures(cfg, steps, evals, args.run_dir, args.fig_dir)
        if not args.watch:
            return
        time.sleep(args.watch)


if __name__ == "__main__":
    main()
