"""Stage 2/3 figures from committed logs, plus the log readers and line-chart helpers shared with monitor.py.

Called at the end of analysis/figures.py (python3 analysis/figures.py). Logs are the job folders committed once a
phase ends: results/stage2/<job>/ (sweep and stable runs), results/stage3/<job>/ (arms), results/stage2/lr_pick.json,
and pod logs at results/stage{2,3}/pod-<tag>/gpu.csv when committed. A figure whose logs are not committed yet is
skipped with one printed line.

Same static light-surface SVG style as figures.py (its palette, fonts and title/subtitle header), one y-axis per
panel. Each figure is also written as a PNG with `rsvg-convert -z 2 -b white`, the command the committed Stage 0/1
PNGs were made with; without rsvg-convert only the SVG is written. Pure standard library.
"""
import csv
from datetime import datetime, timezone
from html import escape
import io
import json
import math
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import textwrap

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figures as base  # noqa: E402
from figures import GRID, INK, INK2, S1, S2, S3, S4, S5, SURFACE  # noqa: E402
from lr_pick import NOISE, SEED0, WARMUP_TOKENS  # noqa: E402

S6, S7, S8 = "#008a17", "#6a4ce2", "#ec4647"  # reference palette slots 6-8 (light), for a sixth to eighth line
SLOTS = (S1, S2, S3, S4, S5, S6, S7, S8)
SEEDS = (0, 1, 2)
EMA_BETA = 0.98
GUARD_TOK_S = 150_000  # runpod/PLAN.md: below this on real data the pod is stopped and the plan comes back
RSVG = shutil.which("rsvg-convert")


class Missing(Exception):
    """The logs a figure needs are not committed yet: the figure is skipped, not failed."""


# ---------------------------------------------------------------- log readers (shared with monitor.py)

def parse_log(text):
    """train_log.csv rows as floats. Columns an older log lacks (nonfinite, time) are simply absent from the row;
    a row cut off mid-write (no loss) is dropped."""
    rows = []
    for raw in csv.DictReader(io.StringIO(text)):
        row = {}
        for key, value in raw.items():
            if key is None or value in (None, ""):
                continue
            try:
                row[key.strip()] = float(value)
            except ValueError:
                pass
        if {"step", "tokens", "loss"} <= set(row):
            rows.append(row)
    return rows


def parse_jsonl(text):
    out = []
    for line in text.splitlines():
        try:
            out.append(json.loads(line))
        except ValueError:
            pass  # blank or cut off mid-write
    return out


def parse_gpu_csv(text):
    """Raw `nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,temperature.gpu,power.draw --format=csv
    -l 30` output. The timestamp has no zone; the pod clock is read as UTC (Runpod containers run in UTC)."""
    out = []
    for line in text.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3:
            continue
        for layout in ("%Y/%m/%d %H:%M:%S.%f", "%Y/%m/%d %H:%M:%S"):
            try:
                t = datetime.strptime(parts[0], layout).replace(tzinfo=timezone.utc).timestamp()
                break
            except ValueError:
                t = None
        try:
            util, mem = float(parts[1].split()[0]), float(parts[2].split()[0])
        except (ValueError, IndexError):
            continue
        if t is not None:
            out.append({"time": t, "util": util, "mem_mib": mem})
    return out


def parse_disk_csv(text):
    rows = []
    for raw in csv.DictReader(io.StringIO(text)):
        try:
            rows.append({k: float(raw[k]) for k in ("time", "used_gb", "total_gb")})
        except (KeyError, TypeError, ValueError):
            pass
    return rows


def read_text(path):
    return Path(path).read_text(encoding="utf-8")


def need(path):
    path = Path(path)
    if not path.is_file():
        raise Missing(f"{rel(path)} not committed yet")
    return path


def rel(path):
    try:
        return str(Path(path).resolve().relative_to(base.ROOT))
    except ValueError:
        return str(path)


def ema(values, beta=EMA_BETA):
    """e_0 = x_0, e_i = beta * e_(i-1) + (1 - beta) * x_i; a non-finite x_i (fp16 overflow) carries e_(i-1)."""
    out, e = [], None
    for x in values:
        if math.isfinite(x):
            e = x if e is None else beta * e + (1 - beta) * x
        out.append(e if e is not None else float("nan"))
    return out


def final_full(evals):
    full = [e for e in evals if e.get("final") and e.get("full")]
    return full[-1] if full else None


def periodic(evals, key="val_mix"):
    return [e for e in evals if not e.get("final") and e.get(key) is not None]


def own_rows(rows, logs):
    """The rows after the longest other log that is a prefix of this one: a branch copies its parent's log and the
    seed-0 stable run continues a copy of its sweep run, so those rows belong to the parent."""
    def sig(r):
        return r.get("step"), r.get("tokens"), r.get("loss"), r.get("time")
    cut = 0
    for other in logs:
        n = len(other)
        if other is not rows and cut < n < len(rows) and sig(other[0]) == sig(rows[0]) and sig(other[-1]) == sig(rows[n - 1]):
            cut = n
    return rows[cut:]


def spikes(rows, warmup=WARMUP_TOKENS, factor=1.5):
    """Rule 2 of the LR pick (analysis/lr_pick.py): after warmup, steps whose raw training loss exceeds `factor` x
    the running minimum. Yields (row, running_min)."""
    running = float("inf")
    for r in rows:
        if r["tokens"] <= warmup:
            continue
        running = min(running, r["loss"])
        if r["loss"] > factor * running:
            yield r, running


def lr_label(lr):
    mantissa, exponent = f"{lr:.0e}".split("e")
    return f"{mantissa}e{int(exponent)}"


def token_fmt(hi):
    if hi >= 5e8:
        return lambda v: "0" if v == 0 else f"{v / 1e9:.2f}".rstrip("0").rstrip(".") + "B"
    return lambda v: "0" if v == 0 else f"{v / 1e6:.0f}M"


def bench_tok_s(results):
    """Best Track N config of the Stage 0b RTX 4090 benchmark (random tokens), or None if not committed."""
    path = Path(results) / "stage0/runpod-bench-rtx-4090.json"
    if not path.is_file():
        return None
    return json.loads(read_text(path))["official"]["n"]["best"]["nano_50m"]["tok_per_s"]


def bin_median(times, values, width=60.0):
    """Median of values per `width`-second bin of time, as (bin centre, median) points."""
    bins = {}
    for t, v in zip(times, values):
        bins.setdefault(math.floor(t / width), []).append(v)
    return [((k + 0.5) * width, statistics.median(vs)) for k, vs in sorted(bins.items())]


def gaps_broken(points, gap):
    """Insert a break (None, None) wherever consecutive x values are more than `gap` apart (no line across a gap)."""
    out = []
    for point in points:
        if out and out[-1][0] is not None and point[0] - out[-1][0] > gap:
            out.append((None, None))
        out.append(point)
    return out


def thin(points, n=600):
    if len(points) <= n:
        return points
    step = math.ceil(len(points) / n)
    return points[::step] + ([points[-1]] if (len(points) - 1) % step else [])


# ---------------------------------------------------------------- drawing helpers (figures.py style)

def t(x, y, s, size=13, color=INK, anchor="start", weight="normal"):
    return base.text(x, y, escape(str(s), quote=False), size, color, anchor, weight)


def nice_step(span, n=5):
    raw = span / max(n, 1)
    if raw <= 0:
        return 1.0
    mag = 10 ** math.floor(math.log10(raw))
    return next(m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw * (1 - 1e-9))


def nice_ticks(lo, hi, n=5):
    step = nice_step(hi - lo, n)
    v, out = math.ceil(lo / step - 1e-9) * step, []
    while v <= hi + step * 1e-9:
        out.append(round(v, 12))
        v += step
    return out


def padded(values, pad=0.06, floor=None):
    values = [v for v in values if v is not None and math.isfinite(v)]
    if not values:
        return 0.0, 1.0
    lo, hi = min(values), max(values)
    span = hi - lo or abs(hi) * 0.1 or 1.0
    lo, hi = lo - pad * span, hi + pad * span
    return (max(lo, floor) if floor is not None else lo), hi


def time_ticks(t0, t1, n=6):
    step = next((s for s in (60, 300, 600, 900, 1800, 3600, 7200, 10800, 21600, 43200, 86400)
                 if (t1 - t0) / s <= n), 86400 * math.ceil((t1 - t0) / 86400 / n))
    first = math.ceil(t0 / step) * step
    return list(range(int(first), int(t1) + 1, int(step)))


def clock(span):
    layout = "%H:%M" if span < 86400 else "%d %H:%M"
    return lambda v: datetime.fromtimestamp(v, timezone.utc).strftime(layout)


def utc_day(t0):
    return datetime.fromtimestamp(t0, timezone.utc).strftime("%Y-%m-%d")


class Axes:
    """One panel: a pixel box (left, top, right, bottom) and data limits, one y-axis. Marks are clipped to the box."""

    def __init__(self, name, box, xlim, ylim):
        self.left, self.top, self.right, self.bottom = box
        self.xlo, self.xhi = xlim if xlim[1] > xlim[0] else (xlim[0], xlim[0] + 1)
        self.ylo, self.yhi = ylim if ylim[1] > ylim[0] else (ylim[0], ylim[0] + 1)
        self.clip = f"clip-{name}"
        self.body = [f"<clipPath id='{self.clip}'><rect x='{self.left}' y='{self.top - 3}' "
                     f"width='{self.right - self.left}' height='{self.bottom - self.top + 6}'/></clipPath>"]

    def X(self, v):
        return self.left + (v - self.xlo) * (self.right - self.left) / (self.xhi - self.xlo)

    def Y(self, v):
        return self.bottom - (v - self.ylo) * (self.bottom - self.top) / (self.yhi - self.ylo)

    def Yc(self, v):
        """Y clamped to the box (for labels of marks that may sit outside the limits)."""
        return min(max(self.Y(v), self.top), self.bottom)

    def yaxis(self, ticks, fmt, label=None):
        for v in ticks:
            y = self.Y(v)
            self.body.append(f"<line x1='{self.left}' x2='{self.right}' y1='{y:.1f}' y2='{y:.1f}' stroke='{GRID}'/>")
            self.body.append(t(self.left - 8, y + 4, fmt(v), 12, INK2, "end"))
        if label:
            self.body.append(t(self.left, self.top - 10, label, 12, INK2))

    def xaxis(self, ticks, fmt, label=None):
        for v in ticks:
            self.body.append(t(self.X(v), self.bottom + 18, fmt(v), 12, INK2, "middle"))
        if label:
            self.body.append(t((self.left + self.right) / 2, self.bottom + 38, label, 12, INK2, "middle"))

    def line(self, points, color, width=2, dash=None):
        segments, current = [], []
        for x, y in points:
            if x is None or y is None or not (math.isfinite(x) and math.isfinite(y)):
                if current:
                    segments.append(current)
                current = []
                continue
            current.append(f"{self.X(x):.1f},{self.Y(y):.1f}")
        segments.append(current)
        extra = f" stroke-dasharray='{dash}'" if dash else ""
        for seg in segments:
            if len(seg) >= 2:
                self.body.append(f"<polyline points='{' '.join(seg)}' fill='none' stroke='{color}' stroke-width='{width}' "
                                 f"stroke-linejoin='round' stroke-linecap='round'{extra} clip-path='url(#{self.clip})'/>")

    def dot(self, x, y, color, r=4):
        if y is None or not math.isfinite(y):
            return
        self.body.append(f"<circle cx='{self.X(x):.1f}' cy='{self.Yc(y):.1f}' r='{r}' fill='{color}' stroke='{SURFACE}' "
                         f"stroke-width='2'/>")

    def cross(self, x, y, color, size=5):
        cx, cy = self.X(x), self.Yc(y)
        for dx in (size, -size):
            self.body.append(f"<line x1='{cx - dx:.1f}' y1='{cy - size:.1f}' x2='{cx + dx:.1f}' y2='{cy + size:.1f}' "
                             f"stroke='{color}' stroke-width='2' stroke-linecap='round'/>")

    def hband(self, lo, hi, color=INK, opacity=0.07):
        y0, y1 = self.Yc(hi), self.Yc(lo)
        self.body.append(f"<rect x='{self.left}' y='{y0:.1f}' width='{self.right - self.left}' height='{max(y1 - y0, 1):.1f}' "
                         f"fill='{color}' fill-opacity='{opacity}'/>")

    def hline(self, v, label=None, below=False):
        """Reference line: 1.5px dashed, secondary ink, full width, named at its right end."""
        if not self.ylo <= v <= self.yhi:
            return
        y = self.Y(v)
        self.body.append(f"<line x1='{self.left}' x2='{self.right}' y1='{y:.1f}' y2='{y:.1f}' stroke='{INK2}' "
                         f"stroke-width='1.5' stroke-dasharray='6,4'/>")
        if label:
            self.body.append(t(self.right - 4, y + 14 if below else y - 5, label, 11, INK2, "end"))

    def vline(self, v, label=None):
        if not self.xlo <= v <= self.xhi:
            return
        x = self.X(v)
        self.body.append(f"<line x1='{x:.1f}' x2='{x:.1f}' y1='{self.top}' y2='{self.bottom}' stroke='{INK2}' "
                         f"stroke-width='1.5' stroke-dasharray='6,4'/>")
        if label:
            self.body.append(t(x + 5, self.top + 12, label, 11, INK2))


def spread(ys, gap=14, lo=-1e9, hi=1e9):
    """Move label baselines apart by at least `gap` px, keeping their order; returns positions in input order."""
    order = sorted(range(len(ys)), key=lambda i: ys[i])
    placed = {}
    prev = None
    for i in order:
        y = max(ys[i], lo) if prev is None else max(ys[i], prev + gap)
        placed[i], prev = y, y
    over = (prev - hi) if prev is not None and prev > hi else 0
    return [placed[i] - over for i in range(len(ys))]


def end_labels(ax, items, x=None, size=12):
    """Direct labels at line ends: items = [(y value, text)], placed right of the panel without overlapping."""
    if not items:
        return
    ys = spread([ax.Yc(v) + 4 for v, _ in items], gap=size + 2, lo=ax.top + 4, hi=ax.bottom + 4)
    for (_, label), y in zip(items, ys):
        ax.body.append(t(x if x is not None else ax.right + 8, y, label, size, INK))


def legend(x, y, items, max_x=740):
    """Swatches (12px rounded square, or a short dashed stroke) and names; wraps to a new row at max_x."""
    out, x0 = [], x
    for label, color, dash in items:
        width = 34 + len(label) * 6.6
        if x + width > max_x and x > x0:
            x, y = x0, y + 20
        if dash:
            out.append(f"<line x1='{x}' x2='{x + 14}' y1='{y - 4}' y2='{y - 4}' stroke='{color}' stroke-width='2' "
                       f"stroke-dasharray='{dash}'/>")
        else:
            out.append(f"<rect x='{x}' y='{y - 10}' width='12' height='12' rx='2' fill='{color}'/>")
        out.append(t(x + 18, y, label, 12, INK))
        x += width
    return out, y


def strips(body, panels, left, right, top, tlim, ylim, ref, ref_label, fmt, height=56, gap=24, prefix="strip"):
    """Stacked small panels sharing a time axis (one per pod); panels = [(name, [(time, value)])].
    Returns the bottom y of the last strip."""
    y = top
    ticks = time_ticks(*tlim)
    for i, (name, points) in enumerate(panels):
        ax = Axes(f"{prefix}{i}", (left, y, right, y + height), tlim, ylim)
        ax.yaxis([ylim[0], ylim[1]], fmt)
        ax.hline(ref, ref_label, below=True)
        ax.line(gaps_broken(thin(points, 800), 900), S1)
        ax.body.append(t(left, y - 6, name, 12, INK, weight="600"))
        body += ax.body
        y += height + gap
    body += [t(Axes("tick", (left, 0, right, 0), tlim, (0, 1)).X(v), y - gap + 18, clock(tlim[1] - tlim[0])(v), 12, INK2,
               "middle") for v in ticks]
    return y - gap


def notes(texts, x, top, width=118, size=11, color=INK2, weight="normal"):
    """Caption paragraphs wrapped at `width` characters; returns (svg pieces, baseline y for the next line)."""
    out, y = [], top
    for paragraph in texts:
        for line in textwrap.wrap(paragraph, width):
            out.append(t(x, y, line, size, color, weight=weight))
            y += size + 7
    return out, y


def write_figure(doc, stem):
    """Write <stem>.svg and, with rsvg-convert, <stem>.png at 2x on white (as the committed PNGs). Returns the paths."""
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    svg_path = stem.parent / f"{stem.name}.svg"
    svg_path.write_text(doc, encoding="utf-8")
    written = [svg_path]
    if RSVG:
        png = stem.parent / f"{stem.name}.png"
        subprocess.run([RSVG, "-z", "2", "-b", "white", "-o", str(png), str(svg_path)], check=True)
        written.append(png)
    return written


# ---------------------------------------------------------------- Stage 2: LR sweep

def load_lr_pick(doc):
    return json.loads(read_text(doc)) if isinstance(doc, (str, Path)) else doc


def sweep_clause_table(doc):
    """Markdown table of the four LR-rule clauses per sweep LR, from lr_pick.json (dict or path), for STAGE2.md."""
    doc = load_lr_pick(doc)
    pick = doc.get("pick")

    def pf(ok):
        return "pass" if ok else "**fail**"

    def val(v):
        return f"{v:.4f}" if v is not None else "none"
    lines = ["| Peak LR | 1. non-finite steps ≤ 1% | 2. no loss spike after warmup | 3. final full val_mix within tolerance "
             "| 4. no upward drift | Finished | Stable |",
             "| --- | --- | --- | --- | --- | --- | --- |"]
    for key in sorted(doc["runs"], key=float):
        r = doc["runs"][key]
        name = lr_label(float(key)) + (" (pick)" if pick is not None and abs(float(key) - pick) < 1e-12 else "")
        lines.append(f"| {name} | {pf(r['rule1_nonfinite_ok'])} ({r['nonfinite_fraction']:.2%}) | {pf(r['rule2_no_spike'])} "
                     f"| {pf(r['rule3_within_tolerance'])} ({val(r['final_val_mix'])}) | {pf(r['rule4_no_upward_drift'])} "
                     f"| {'yes' if r['finished'] else 'no'} | {'**yes**' if r['stable'] else 'no'} |")
    noise = doc.get("noise_run")
    if noise:
        lines.append(f"| 1e-3, seed 1 (noise run) | {pf(noise['rule1_nonfinite_ok'])} ({noise['nonfinite_fraction']:.2%}) "
                     f"| {pf(noise['rule2_no_spike'])} | n/a ({val(noise['final_val_mix'])}) "
                     f"| {pf(noise['rule4_no_upward_drift'])} | {'yes' if noise['finished'] else 'no'} | n/a |")
    noise_text = (f"seed noise at 1e-3 {doc['seed_noise_fraction']:.2%}" if doc.get("seed_noise_fraction") is not None
                  else "no seed-noise run")
    outcome = (f"Pick: **{lr_label(pick)}**, the largest LR that passes all four clauses." if pick is not None
               else f"No LR passes all four clauses: {doc.get('action')}.")
    lines += ["", f"Tolerance {doc['tolerance']:.1%} ({noise_text}); best final full val_mix "
                  f"{val(doc.get('best_final_val_mix'))}. {outcome}"]
    return "\n".join(lines) + "\n"


def sweep_runs(stage2):
    runs = []
    for i, (lr, name) in enumerate(sorted(SEED0.items())):
        folder = stage2 / name
        runs.append(dict(name=name, label=lr_label(lr), lr=lr, color=SLOTS[i], dash=None,
                         rows=parse_log(read_text(need(folder / "train_log.csv"))),
                         evals=parse_jsonl(read_text(need(folder / "eval.jsonl")))))
        if not runs[-1]["rows"]:
            raise Missing(f"{rel(folder / 'train_log.csv')} has no rows yet")
    folder = stage2 / NOISE
    if (folder / "train_log.csv").is_file() and (folder / "eval.jsonl").is_file():
        runs.append(dict(name=NOISE, label="1e-3 seed 1", lr=1e-3, color=S1, dash="5,4",
                         rows=parse_log(read_text(folder / "train_log.csv")),
                         evals=parse_jsonl(read_text(folder / "eval.jsonl"))))
    return runs


def sweep_figure(results):
    stage2 = Path(results) / "stage2"
    runs = sweep_runs(stage2)
    doc = load_lr_pick(need(stage2 / "lr_pick.json"))
    pick, tol, best = doc.get("pick"), doc["tolerance"], doc.get("best_final_val_mix")
    W, H = 1040, 650
    body = []
    items = [(r["label"] + (" (noise run)" if r["dash"] else "") + (" · pick" if not r["dash"] and pick is not None
              and abs(r["lr"] - pick) < 1e-12 else ""), r["color"], r["dash"]) for r in runs]
    leg, _ = legend(24, 84, items, max_x=640)
    body += leg
    xhi = max(r["rows"][-1]["tokens"] for r in runs if r["rows"])
    fmt_x = token_fmt(xhi)
    xticks = nice_ticks(0, xhi, 5)
    # Panel A: training loss (EMA), rule-2 limit band, spike markers.
    for r in runs:
        r["ema"] = ema([row["loss"] for row in r["rows"]])
        finite = [row["loss"] for row in r["rows"] if row["tokens"] > WARMUP_TOKENS and math.isfinite(row["loss"])]
        r["runmin"] = min(finite) if finite else None
        r["spike"] = next(spikes(r["rows"]), None)
    after = [e for r in runs for row, e in zip(r["rows"], r["ema"]) if row["tokens"] >= WARMUP_TOKENS]
    mins = [1.5 * r["runmin"] for r in runs if r["runmin"] is not None]
    a = Axes("sweep-train", (80, 132, 600, 316), (0, xhi), padded(after + mins))
    a.yaxis(nice_ticks(a.ylo, a.yhi, 4), lambda v: f"{v:g}", "training loss, EMA (β = 0.98) of the per-step loss")
    a.xaxis(xticks, fmt_x)
    if mins:
        a.hband(min(mins), max(mins))
        a.body.append(t(a.X(0.2 * xhi), a.Yc(max(mins)) - 6, f"rule 2 limit at the end of each run: 1.5× its running "
                        f"min ({min(mins):.2f}–{max(mins):.2f})", 11, INK2))
    a.vline(WARMUP_TOKENS, "warmup ends at 8M: rule 2 starts")
    for r in runs:
        a.line(thin(list(zip((row["tokens"] for row in r["rows"]), r["ema"]))), r["color"], dash=r["dash"])
    for r in runs:
        if r["spike"]:
            row, running = r["spike"]
            a.cross(row["tokens"], row["loss"], r["color"])
            a.body.append(t(a.X(row["tokens"]) + 8, a.Yc(row["loss"]) + 4, f"{r['label']} spike, step {row['step']:.0f}",
                            11, INK))
    end_labels(a, [(r["ema"][-1], r["label"]) for r in runs if r["ema"]])
    # Panel B: val_mix, periodic evals and final full validation, rule-3 band.
    vals, finals = [], {}
    for r in runs:
        r["val"] = [(e["tokens"], e["val_mix"]) for e in periodic(r["evals"])]
        vals += [v for tok, v in r["val"] if tok >= 0.25 * xhi]  # earlier evals leave the top: the end decides rule 3
        f = final_full(r["evals"])
        if f and f.get("val_mix") is not None:
            finals[r["name"]] = (f["tokens"], f["val_mix"])
    band = (best, best * (1 + tol)) if best is not None else None
    b = Axes("sweep-val", (80, 392, 600, 560), (0, xhi), padded(vals + [v for _, v in finals.values()] + list(band or [])))
    b.yaxis(nice_ticks(b.ylo, b.yhi, 4), lambda v: f"{v:g}", "val_mix loss")
    b.xaxis(xticks, fmt_x, "training tokens")
    if band:
        b.hband(*band)
        b.body.append(t(b.X(0.2 * xhi), b.Yc(band[1]) - 6, f"rule 3 band: best final val_mix × (1 + {tol:.1%}), "
                        f"{band[0]:.3f}–{band[1]:.3f}", 11, INK2))
    for r in runs:
        b.line(r["val"], r["color"], dash=r["dash"])
    labels = []
    for r in runs:
        if r["name"] in finals:
            tok, v = finals[r["name"]]
            b.dot(tok, v, r["color"])
            is_pick = not r["dash"] and pick is not None and abs(r["lr"] - pick) < 1e-12
            labels.append((v, f"{r['label']} {v:.3f}" + (" ← pick" if is_pick else "")))
    end_labels(b, labels)
    body += a.body + b.body
    body += sweep_table(doc, 720, 132)
    body.append(t(24, H - 34, "Lines: training loss EMA and periodic val_mix (20 fixed batches every 10M tokens). Dots: "
                  "final full validation (every val_mix token), the number rule 3 uses.", 11, INK2))
    body.append(t(24, H - 16, "Rule 2 is applied to the raw per-step loss after the 8M-token warmup; × marks a run's first "
                  "spike. Clause results are read from results/stage2/lr_pick.json (analysis/lr_pick.py).", 11, INK2))
    subtitle = (f"Pick: peak LR {lr_label(pick)}, the largest LR passing all four pre-registered clauses "
                f"(tolerance {tol:.1%})." if pick is not None
                else f"No LR passes all four clauses: {doc.get('action')}.")
    return base.svg(W, H, body, "Stage 2 LR sweep: nano 50M, 100M tokens per run", subtitle)


def sweep_table(doc, x, y):
    """Side table: the four clauses per LR, pass/fail with the number behind each."""
    pick = doc.get("pick")
    cols = [(x, ("peak", "LR")), (x + 52, ("1 non-finite", "≤ 1%")), (x + 130, ("2 no", "spike")),
            (x + 176, ("3 val_mix", "in tol.")), (x + 238, ("4 no", "drift")), (x + 280, ("", "stable"))]
    out = [t(x, y - 18, "LR rule, clause by clause", 13, INK, weight="600")]
    for cx, (h1, h2) in cols:
        out += [t(cx, y + 4, h1, 11, INK2), t(cx, y + 18, h2, 11, INK2)]
    out.append(f"<line x1='{x}' x2='{x + 292}' y1='{y + 26}' y2='{y + 26}' stroke='{GRID}'/>")

    def cell(cx, cy, ok, detail=""):
        out.append(t(cx, cy, "pass" if ok else "FAIL", 13, INK, weight="normal" if ok else "600"))
        if detail:
            out.append(t(cx, cy + 15, detail, 11, INK2))
    cy = y + 46
    for key in sorted(doc["runs"], key=float):
        r = doc["runs"][key]
        lr = float(key)
        out.append(t(x, cy, lr_label(lr), 13, INK, weight="600" if pick is not None and abs(lr - pick) < 1e-12 else "normal"))
        cell(cols[1][0], cy, r["rule1_nonfinite_ok"], f"{r['nonfinite_fraction']:.2%}")
        cell(cols[2][0], cy, r["rule2_no_spike"])
        cell(cols[3][0], cy, r["rule3_within_tolerance"],
             f"{r['final_val_mix']:.3f}" if r["final_val_mix"] is not None else "no final")
        cell(cols[4][0], cy, r["rule4_no_upward_drift"])
        out.append(t(cols[5][0], cy, "yes" if r["stable"] else "no", 13, INK, weight="600" if r["stable"] else "normal"))
        if not r["finished"]:
            out.append(t(cols[5][0], cy + 15, "unfinished", 11, INK2))
        out.append(f"<line x1='{x}' x2='{x + 292}' y1='{cy + 24}' y2='{cy + 24}' stroke='{GRID}'/>")
        cy += 44
    noise = doc.get("noise_run")
    notes = []
    if noise:
        notes.append(f"1e-3 seed 1: final val_mix {noise['final_val_mix']:.3f}" if noise["final_val_mix"] is not None
                     else "1e-3 seed 1: no final full val")
    if doc.get("seed_noise_fraction") is not None:
        notes.append(f"seed noise at 1e-3: {doc['seed_noise_fraction']:.2%}")
    notes.append(f"tolerance {doc['tolerance']:.1%} (3× seed noise if that is above 2%)")
    if doc.get("best_final_val_mix") is not None:
        notes.append(f"best seed-0 final val_mix {doc['best_final_val_mix']:.3f}")
    notes.append(f"pick: {lr_label(pick)} (largest stable LR)" if pick is not None else "pick: none (re-sweep)")
    for i, note in enumerate(notes):
        out.append(t(x, cy + 6 + 18 * i, note, 12, INK if note.startswith("pick") else INK2,
                     weight="600" if note.startswith("pick") else "normal"))
    return out


# ---------------------------------------------------------------- Stage 2: stable runs

def stable_figure(results, seed):
    folder = Path(results) / f"stage2/n-s{seed}-stable"
    rows = parse_log(read_text(need(folder / "train_log.csv")))
    evals = parse_jsonl(read_text(need(folder / "eval.jsonl")))
    cfg = json.loads(read_text(folder / "config.json")) if (folder / "config.json").is_file() else {}
    if not rows:
        raise Missing(f"{rel(folder / 'train_log.csv')} has no rows yet")
    xhi = max(cfg.get("total_tokens") or 0, rows[-1]["tokens"])
    e = ema([r["loss"] for r in rows])
    series = [("train loss (EMA)", S1, list(zip((r["tokens"] for r in rows), e)))]
    for key, color in (("val_mix", S2), ("val_fwe", S3)):
        series.append((key, color, [(ev["tokens"], ev[key]) for ev in periodic(evals, key)]))
    final = final_full(evals)
    if final and final["tokens"] < 0.99 * xhi:
        final = None  # seed 0's folder starts as a copy of its sweep run, whose final line is at 100M
    W = 760
    vals = [v for _, _, pts in series for tok, v in pts if tok >= WARMUP_TOKENS]
    if final:
        vals += [final.get("val_mix"), final.get("val_fwe")]
    ax = Axes(f"stable{seed}", (80, 112, 620, 356), (0, xhi), padded(vals))
    ax.yaxis(nice_ticks(ax.ylo, ax.yhi, 5), lambda v: f"{v:g}", "loss")
    ax.xaxis(nice_ticks(0, xhi, 4), token_fmt(xhi), "training tokens")
    if seed == 0:
        ax.vline(1e8, "end of the sweep run (resumed)")
    for _, color, pts in series:
        ax.line(thin(pts), color)
    if final:
        for key, color in (("val_mix", S2), ("val_fwe", S3)):
            if final.get(key) is not None:
                ax.dot(final["tokens"], final[key], color)
    end_labels(ax, [(pts[-1][1], name) for name, _, pts in series if pts])
    # LR schedule inset, upper right (the loss curves are low there).
    lrs = [(r["tokens"], r["lr"]) for r in rows if "lr" in r]
    peak = cfg.get("peak_lr") if isinstance(cfg.get("peak_lr"), (int, float)) else max((v for _, v in lrs), default=1.0)
    box = (ax.right - 220, ax.top + 14, ax.right - 16, ax.top + 70)
    inset = Axes(f"stable{seed}-lr", box, (0, xhi), (0, peak * 1.15))
    body = [f"<rect x='{box[0] - 44}' y='{box[1] - 22}' width='{box[2] - box[0] + 56}' height='{box[3] - box[1] + 44}' "
            f"fill='{SURFACE}' stroke='{GRID}'/>"]
    inset.yaxis([0, peak], lambda v: "0" if v == 0 else lr_label(v))
    inset.line(thin(lrs), INK2)
    inset.body.append(t(box[0], box[1] - 8, "LR schedule (warmup 8M, then constant)", 11, INK2))
    inset.body.append(t(box[0], box[3] + 14, "0", 11, INK2, "middle"))
    inset.body.append(t(box[2], box[3] + 14, token_fmt(xhi)(xhi), 11, INK2, "middle"))
    leg, _ = legend(24, 84, [(name, color, None) for name, color, _ in series])
    body = leg + ax.body + body + inset.body
    captions = ["Train: EMA (β = 0.98) of the per-step loss. val_mix / val_fwe: periodic eval on 20 fixed batches every "
                "10M tokens; dots: final full validation (every held-out token)."]
    if seed == 0:
        captions.append("Seed 0's first 100M tokens are its sweep run at the picked LR, resumed (not restarted) by raising "
                        "total_tokens (LR_SWEEP_PREREG.md amendment 4).")
    caption, H = notes(captions, 24, ax.bottom + 70)
    body += caption
    if final:
        sub = (f"Final full validation at {token_fmt(xhi)(final['tokens'])}: val_mix {final['val_mix']:.3f}, "
               f"val_fwe {final['val_fwe']:.3f}; peak LR {lr_label(peak)}.")
    else:
        sub = f"No final full validation yet; last logged step at {token_fmt(xhi)(rows[-1]['tokens'])} tokens."
    return base.svg(W, H, body, f"Stage 2 stable run, seed {seed}: loss over 0–{token_fmt(xhi)(xhi)} tokens", sub)


# ---------------------------------------------------------------- Stage 2: throughput

def job_logs(stage_dir):
    return {p.parent.name: parse_log(read_text(p)) for p in sorted(Path(stage_dir).glob("*/train_log.csv"))
            if not p.parent.name.startswith("pod-")}


def pod_gpu(results):
    out = []
    for path in sorted(Path(results).glob("stage*/pod-*/gpu.csv")):
        rows = parse_gpu_csv(read_text(path))
        if rows:
            out.append((path.parent.name, [(r["time"], r["util"]) for r in rows]))
    return out


def throughput_svg(series, gpu, bench, title, subtitle, caption, untimed=()):
    """tok/s over wall-clock per job (one-minute medians), benchmark and guard lines; GPU strips below if given.
    series = [(job, [(unix time, tok/s)])], gpu = [(pod, [(unix time, util %)])] or None."""
    times = [x for _, pts in series for x, _ in pts]
    tlim = (min(times) - 120, max(times) + 120)
    gpu = None if gpu is None else [(name, [(x, v) for x, v in pts if tlim[0] <= x <= tlim[1]]) for name, pts in gpu]
    gpu = None if gpu is None else [(name, pts) for name, pts in gpu if pts]
    vals = [v for _, pts in series for _, v in pts] + [GUARD_TOK_S] + ([bench] if bench else [])
    W = 760
    body = []
    leg, ly = legend(24, 84, [(name, SLOTS[i] if i < len(SLOTS) else INK2, None) for i, (name, _) in enumerate(series)])
    body += leg
    top = ly + 34
    ax = Axes("tok", (80, top, 700, top + 200), tlim, padded(vals, 0.08, floor=0))
    ax.yaxis(nice_ticks(ax.ylo, ax.yhi, 4), lambda v: f"{v / 1000:.0f}k", "tokens per second (one-minute medians)")
    ax.hline(GUARD_TOK_S, "guard 150k: below it the pod is stopped")
    if bench:
        ax.hline(bench, f"benchmark {bench / 1000:.0f}k (random tokens, Stage 0b)")
    for i, (_, pts) in enumerate(series):
        ax.line(gaps_broken(thin(pts, 900), 300), SLOTS[i] if i < len(SLOTS) else INK2)
    body += ax.body
    if gpu is None:
        bottom = ax.bottom
        body += [t(ax.X(v), bottom + 18, clock(tlim[1] - tlim[0])(v), 12, INK2, "middle") for v in time_ticks(*tlim)]
    else:
        body += [t(ax.X(v), ax.bottom + 18, clock(tlim[1] - tlim[0])(v), 12, INK2, "middle") for v in time_ticks(*tlim)]
        if gpu:
            body.append(t(80, ax.bottom + 52, "GPU utilisation, % (nvidia-smi every 30 s)", 12, INK2))
            bottom = strips(body, gpu, 80, 700, ax.bottom + 82, tlim, (0, 100), 70, "70%: data loading bound",
                            lambda v: f"{v:.0f}", prefix="gpu")
        else:
            body.append(t(80, ax.bottom + 52, "GPU utilisation: no pod gpu.csv committed (results/stage*/pod-*/gpu.csv).",
                          12, INK2))
            bottom = ax.bottom + 52
    body.append(t(80, bottom + 40, f"wall-clock, UTC, starting {utc_day(tlim[0])}", 12, INK2))
    lines = list(caption) + ([f"No time column (not drawn): {', '.join(untimed)}."] if untimed else [])
    for i, line in enumerate(lines):
        body.append(t(24, bottom + 70 + 18 * i, line, 11, INK2))
    return base.svg(W, int(bottom + 70 + 18 * len(lines)), body, title, subtitle)


def tok_series(logs):
    """Own rows per job (inherited parent rows dropped), as one-minute medians over the time column."""
    all_logs = list(logs.values())
    series, untimed = [], []
    for name, rows in logs.items():
        own = [r for r in own_rows(rows, all_logs) if "time" in r and "tok_per_s" in r]
        if own:
            series.append((name, bin_median([r["time"] for r in own], [r["tok_per_s"] for r in own])))
        elif rows:
            untimed.append(name)
    series.sort(key=lambda s: s[1][0][0])
    return series, untimed


def throughput_figure(results):
    logs = job_logs(Path(results) / "stage2")
    series, untimed = tok_series(logs)
    if not series:
        raise Missing(f"{rel(Path(results) / 'stage2')}/<job>/train_log.csv with a time column not committed yet")
    bench = bench_tok_s(results)
    medians = [statistics.median(v for _, v in pts) for _, pts in series]
    sub = (f"Real training data; median tok/s per job {min(medians) / 1000:.0f}k–{max(medians) / 1000:.0f}k"
           + (f" vs {bench / 1000:.0f}k in the random-token benchmark." if bench else "."))
    caption = ["Each job's own steps only (the seed-0 stable run's copy of its sweep run's log is drawn once). Per-step "
               "tok/s excludes eval and checkpoint time."]
    return throughput_svg(series, pod_gpu(results), bench, "Stage 2 training throughput on one RTX 4090", sub, caption,
                          untimed)


# ---------------------------------------------------------------- Stage 3: arms and merge

def arms_figure(results, seed):
    results = Path(results)
    stable = results / f"stage2/n-s{seed}-stable"
    a_final = final_full(parse_jsonl(read_text(need(stable / "eval.jsonl"))))
    total = json.loads(read_text(stable / "config.json")).get("total_tokens") if (stable / "config.json").is_file() else None
    if a_final is None or (total and a_final["tokens"] < 0.99 * total):
        # Seed 0's folder starts as a copy of its sweep run, whose final line is at 100M, not 0.8B.
        raise Missing(f"{rel(stable / 'eval.jsonl')} has no final full-val line at total_tokens yet")
    arms = {}
    for arm, color in (("B", S2), ("C", S3)):
        folder = results / f"stage3/n-s{seed}-{arm}"
        evals = parse_jsonl(read_text(need(folder / "eval.jsonl")))
        rows = parse_log(read_text(need(folder / "train_log.csv")))
        arms[arm] = dict(color=color, val=[(e["tokens"], e["val_mix"]) for e in periodic(evals) if e["tokens"] >= a_final["tokens"]],
                         final=final_full(evals), lr=[(r["tokens"], r["lr"]) for r in rows if r["tokens"] >= a_final["tokens"]])
    merge_path = results / f"stage3/n-s{seed}-D/merge.json"
    merge = json.loads(read_text(merge_path)) if merge_path.is_file() else None
    d_val = (merge.get("eval") or {}).get("val_mix") if merge else None
    xlo = a_final["tokens"]
    xhi = max([tok for arm in arms.values() for tok, _ in arm["val"] + arm["lr"]] + [xlo + 1])
    finals = {k: v["final"]["val_mix"] for k, v in arms.items() if v["final"]}
    W = 760
    vals = [v for arm in arms.values() for _, v in arm["val"]] + list(finals.values()) + [a_final["val_mix"]]
    vals += [d_val] if d_val is not None else []
    ax = Axes(f"arms{seed}", (80, 112, 470, 330), (xlo, xhi), padded(vals, 0.1))
    ax.yaxis(nice_ticks(ax.ylo, ax.yhi, 4), lambda v: f"{v:g}", "val_mix loss")
    a_y = a_final["val_mix"]
    ax.body.append(f"<line x1='{ax.left}' x2='{ax.right}' y1='{ax.Y(a_y):.1f}' y2='{ax.Y(a_y):.1f}' stroke='{S1}' "
                   f"stroke-width='1' stroke-dasharray='2,3'/>")
    for arm in arms.values():
        ax.line(arm["val"], arm["color"])
    labels = []
    for name, arm in arms.items():
        if arm["final"]:
            ax.dot(arm["final"]["tokens"], arm["final"]["val_mix"], arm["color"])
            labels.append((arm["final"]["val_mix"], f"{name} {arm['final']['val_mix']:.3f}"))
    if d_val is not None:
        ax.dot(xhi, d_val, S4)
        labels.append((d_val, f"D {d_val:.3f} (merge)"))
    ax.dot(xlo, a_y, S1)
    end_labels(ax, labels + [(a_y, f"A {a_y:.3f} (0.8B, dotted)")])
    # Gap brackets right of the end labels, on full-validation numbers: B - C, then B - A.
    gaps = []
    if "B" in finals:
        for x, other, value in ((ax.right + 128, "C", finals.get("C")), (ax.right + 144, "A", a_y)):
            if value is None:
                continue
            y0, y1 = ax.Yc(finals["B"]), ax.Yc(value)
            ax.body.append(f"<path d='M{x - 5},{y0:.1f} h5 V{y1:.1f} h-5' fill='none' stroke='{INK}' stroke-width='1.5'/>")
            gaps.append(((y0 + y1) / 2, f"B − {other} = {finals['B'] - value:+.3f}"))
    for (_, label), y in zip(gaps, spread([g[0] + 4 for g in gaps], gap=16)):
        ax.body.append(t(ax.right + 152, y, label, 12, INK, weight="600"))
    # LR panel.
    peak = max([v for arm in arms.values() for _, v in arm["lr"]] + [1e-12])
    lr = Axes(f"arms{seed}-lr", (80, 386, 470, 466), (xlo, xhi), (0, peak * 1.12))
    lr.yaxis([0, peak], lambda v: "0" if v == 0 else lr_label(v), "peak LR schedule")
    lr.xaxis(nice_ticks(xlo, xhi, 4), lambda v: f"{v / 1e9:.2f}B", "training tokens")
    for arm in arms.values():
        lr.line(thin(arm["lr"]), arm["color"])
    lr.dot(xlo, peak, S1)
    end_labels(lr, [(arm["lr"][-1][1], name) for name, arm in arms.items() if arm["lr"]])
    leg, _ = legend(24, 84, [("A stable (0.8B)", S1, None), ("B linear decay", S2, None), ("C constant", S3, None)]
                    + ([("D merge of C's snapshots", S4, None)] if merge else []))
    body = leg + ax.body + lr.body
    g1, y = notes(["G1 is decided only once seed std exists: these gaps are one seed's numbers, not a verdict."], 24,
                  lr.bottom + 76, width=100, size=13, color=INK, weight="600")
    caption, H = notes(["Lines: periodic val_mix on 20 fixed batches. Dots and gaps: full validation (every val_mix "
                        "token). A is the stable run's final full validation at 0.8B.",
                        (f"D: uniform merge of C's {merge.get('k', len(merge.get('sources', [])))} snapshots (merge.json)."
                         if merge else "D: merge.json not committed yet.")], 24, y + 2)
    body += g1 + caption
    sub = "Full-validation val_mix: " + " · ".join(
        [f"A {a_y:.3f}"] + [f"{k} {v:.3f}" for k, v in sorted(finals.items())] + ([f"D {d_val:.3f}"] if d_val is not None else []))
    return base.svg(W, H, body, f"Stage 3 arms, seed {seed}: val_mix from the 0.8B branch point", sub)


def merge_figure(results, seed):
    """C's snapshots and the running uniform merge, from snapshot_evals.jsonl (periodic eval, 20 fixed batches;
    merge_last_k = snapshots averaged so far), plus D's full-validation number from merge.json as a separate mark."""
    results = Path(results)
    snaps = sorted(parse_jsonl(read_text(need(results / f"stage3/n-s{seed}-C/snapshot_evals.jsonl"))),
                   key=lambda e: e["tokens"])
    snaps = [s for s in snaps if s.get("val_mix") is not None]
    if not snaps:
        raise Missing(f"results/stage3/n-s{seed}-C/snapshot_evals.jsonl has no rows")
    merge_path = results / f"stage3/n-s{seed}-D/merge.json"
    merge = json.loads(read_text(merge_path)) if merge_path.is_file() else None
    batches = snaps[-1].get("eval_batches", 20)
    snap_pts = [(s["tokens"], s["val_mix"]) for s in snaps]
    merge_pts = [(s["tokens"], s["merge_val_mix"]) for s in snaps if s.get("merge_val_mix") is not None]
    k_last = next((s.get("merge_last_k") for s in reversed(snaps) if s.get("merge_val_mix") is not None), None)
    step = (snap_pts[-1][0] - snap_pts[0][0]) / max(len(snap_pts) - 1, 1) or 1e7
    xlim = (snap_pts[0][0] - step / 2, snap_pts[-1][0] + step / 2)
    W = 760
    d = (merge.get("eval") or {}).get("val_mix") if merge else None
    vals = [v for _, v in snap_pts + merge_pts] + ([d] if d is not None else [])
    ax = Axes(f"merge{seed}", (80, 136, 560, 360), xlim, padded(vals, 0.1))
    ax.yaxis(nice_ticks(ax.ylo, ax.yhi, 4), lambda v: f"{v:g}", f"val_mix loss ({batches} fixed batches, except D)")
    ax.xaxis(nice_ticks(*xlim, 5), lambda v: f"{v / 1e9:.2f}B", "C snapshot (training tokens)")
    ax.line(snap_pts, S3)
    ax.line(merge_pts, S4)
    for x, y in snap_pts:
        ax.dot(x, y, S3)
    for x, y in merge_pts:
        ax.dot(x, y, S4)
    labels = [(snap_pts[-1][1], f"last snapshot {snap_pts[-1][1]:.3f}")]
    if merge_pts:
        labels.append((merge_pts[-1][1], f"merge of {k_last} {merge_pts[-1][1]:.3f}"))
    if d is not None:
        ax.body.append(f"<rect x='{ax.X(snap_pts[-1][0]) - 5:.1f}' y='{ax.Yc(d) - 5:.1f}' width='10' height='10' rx='2' "
                       f"fill='{INK}' stroke='{SURFACE}' stroke-width='2'/>")
        labels.append((d, f"D {d:.3f} (full val)"))
    end_labels(ax, labels)
    items = [("each C snapshot", S3, None), ("running uniform merge of C's snapshots so far", S4, None)]
    leg, _ = legend(24, 84, items)
    if d is not None:
        leg.append(f"<rect x='{24}' y='{94}' width='10' height='10' rx='2' fill='{INK}'/>")
        leg.append(t(42, 104, f"D, merge of all {merge.get('k', len(merge.get('sources', [])))} (merge.json, "
                     "full validation)", 12, INK))
    body = leg + ax.body
    caption, H = notes([f"Lines: cheap periodic eval on {batches} fixed batches. The merge at a snapshot is the uniform "
                        "average of every C snapshot up to and including it (merge_last_k of them).",
                        "D's square is a full-validation number (every val_mix token), a different estimator from the "
                        "lines: compare D with arms A-C in the arms figure, not with these points."], 24, ax.bottom + 70)
    body += caption
    sub = (f"At {snap_pts[-1][0] / 1e9:.2f}B, on {batches} fixed batches: merge of {k_last} snapshots "
           f"{merge_pts[-1][1]:.3f} vs the last snapshot {snap_pts[-1][1]:.3f} ({merge_pts[-1][1] - snap_pts[-1][1]:+.3f})."
           if merge_pts else "No merge evaluations yet.")
    return base.svg(W, H, body, f"Stage 3 merge, seed {seed}: C's snapshots and their running merge", sub)


# ---------------------------------------------------------------- entry point

def figures_to_make(results):
    out = [("stage2_sweep", lambda: sweep_figure(results))]
    out += [(f"stage2_stable_seed{k}", lambda k=k: stable_figure(results, k)) for k in SEEDS]
    out.append(("stage2_throughput", lambda: throughput_figure(results)))
    out += [(f"stage3_arms_seed{k}", lambda k=k: arms_figure(results, k)) for k in SEEDS]
    out += [(f"stage3_merge_seed{k}", lambda k=k: merge_figure(results, k)) for k in SEEDS]
    return out


def main(fig_dir=None, results=None, out=print):
    """Write every Stage 2/3 figure whose logs are committed; one printed line per skipped figure."""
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
    if written and not RSVG:
        out("rsvg-convert not found: wrote SVG only")
    return written


if __name__ == "__main__":
    main()
