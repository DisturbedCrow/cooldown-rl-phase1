"""Phase 1.6 figures (PREREG P1.1 central figure, P1.2, P1.4, P1.5, P1.6), from committed results only.

    .venv/bin/python -m analysis.phase16.figs        # -> analysis/phase16/fig/*.png + index.json

Every plotted value comes from the analysis JSONs (results/phase16/{predictor,offpolicy,probe,quant}/*.json, written by
the scripts of this folder from the logs) or from analysis/phase15/robust.py's loaders. Nothing is simulated or smoothed.
Palette and conventions as the Phase 1.5 review figures: B blue, C orange, A aqua, D yellow; E arms on one violet ramp
(dose order); B′ and F grey; one marker per algorithm (SFT circle, RL k = 1 triangle, RL k > 1 square; zeroed
negatives: diamond). A point whose Δ val_fwe ≤ 0 is drawn open at the axis floor.
"""
import json
import math
from pathlib import Path
import statistics

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from analysis.phase15 import review_figs as RF  # noqa: E402  (palette, rcParams, helpers)
from analysis.phase15 import robust as R  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results/phase16"
OUT = ROOT / "analysis/phase16/fig"
INDEX = []
ARM = {**RF.ARM, "E05": "#c9b3f5", "E10": "#a585ee", "E25": "#7f57d8", "E50": "#5a33b0", "Bp": "#8a8a8a", "F": "#4d4d4d"}
ARM_LABEL = {"A": "A no cooldown", "B": "B cooldown", "C": "C constant LR", "D": "D merge of C", "E05": "E05", "E10": "E10",
             "E25": "E25", "E50": "E50", "Bp": "B′", "F": "F"}
MARK = {"SFT": "o", "RL k=1": "^", "RL k>1": "s"}


def save(fig, name, title, subtitle, caption, sources):
    h = fig.get_size_inches()[1]
    fig.suptitle(title, x=0.01, y=1 - 0.06 / h, ha="left", va="top", fontsize=12.5, color=RF.INK, weight="bold")
    fig.text(0.01, 1 - 0.34 / h, subtitle, ha="left", va="top", fontsize=9, color=RF.INK2)
    fig.tight_layout(rect=[0, 0, 1, 1 - 0.62 / h])
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.png", facecolor="white")
    plt.close(fig)
    INDEX.append({"file": f"analysis/phase16/fig/{name}.png", "title": title, "caption": caption, "sources": sources})


def load(path):
    p = RES / path
    return json.loads(p.read_text()) if p.exists() else None


def scatter_points(ax, pts, xkey, floor):
    for p in pts:
        x, y = p.get(xkey), p["dfwe"]
        if x is None or x <= 0:
            continue
        m = "D" if p.get("negzero") else MARK[p["alg"]]
        c = ARM.get(p["arm"], "#999999")
        if y > 0:
            ax.scatter([x], [y], marker=m, s=34, color=c, edgecolors="white", linewidths=0.6, zorder=3)
        else:
            ax.scatter([x], [floor], marker=m, s=34, facecolors="none", edgecolors=c, linewidths=1.0, zorder=3)


def legend_handles(arms):
    h = [Line2D([], [], ls="", marker=MARK[a], color=RF.INK2, mfc="none" if False else RF.INK2, label=a)
         for a in ("SFT", "RL k=1", "RL k>1")]
    h.append(Line2D([], [], ls="", marker="D", color=RF.INK2, label="RL k=4, negatives zeroed"))
    h += [Line2D([], [], ls="", marker="o", color=ARM[a], label=ARM_LABEL[a]) for a in arms]
    return h


# 1 ─ the central figure (P1.1)
def fig_central():
    pr = load("predictor/predictor.json")
    if not pr:
        return
    pts = [p for p in pr["points"] if p.get("P") is not None]
    if not pts:
        return
    pos = [p["dfwe"] for p in pts if p["dfwe"] > 0]
    floor = min(pos) / 3 if pos else 1e-5
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.0), sharey=True)
    for ax, key, xl in ((axes[0], "P", "P = ½ · c(g_alg) · ‖Δθ‖²  (pre-fine-tuning directional curvature × move²)"),
                        (axes[1], "kl", "KL(π ‖ π₀), exact per token on 256 eval prompts")):
        scatter_points(ax, pts, key, floor)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel(xl)
        fit = pr["fits"]["pooled"]["P" if key == "P" else "kl"]
        ax.set_title(f"pooled: Spearman ρ {fit['spearman']:.2f}, log–log R² {fit['loglog'].get('r2', float('nan')):.2f} "
                     f"(n {fit['n']})", fontsize=9.5, color=RF.INK2)
    axes[0].set_ylabel("Δ val_fwe (nats, held-out FineWeb-Edu), after − before")
    xs = [p["P"] for p in pts if p["P"] > 0]
    if xs:
        lo, hi = min(xs), max(xs)
        axes[0].plot([lo, hi], [lo, hi], color=RF.AXIS, lw=1, ls="--", zorder=1)
        axes[0].text(hi, hi, " y = x", color=RF.INK2, fontsize=8, va="bottom")
    arms = [a for a in ARM if any(p["arm"] == a for p in pts)]
    axes[1].legend(handles=legend_handles(arms), loc="lower right", fontsize=7.5, ncol=2)
    save(fig, "01_central_forgetting_vs_P_and_KL",
         "Forgetting against the pre-registered predictor P and against KL to the base model",
         "Same points in both panels: every Track N SFT and RL run with a measured Δ val_fwe and ‖Δθ‖ (log–log)",
         "Left: Δ val_fwe vs P = ½ c(g_alg) ‖Δθ‖², c(g) measured at θ₀ before any fine-tuning (R10). Right: the same "
         "runs vs exact KL(π‖π₀). Marker = algorithm, colour = pretraining arm; open markers at the floor are runs with "
         "Δ ≤ 0 (excluded from the log fits, listed in PREDICTOR.md).", ["results/phase16/predictor/predictor.json"])


# 2 ─ off-policy dose (P1.2)
def fig_offpolicy():
    op = load("offpolicy/offpolicy.json")
    if not op:
        return
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.2))
    for ax, key, yl, log in ((axes[0], "dfwe", "Δ val_fwe (nats)", True), (axes[1], "norm", "‖Δθ‖", False),
                             (axes[2], "kl", "KL(π ‖ π₀)", True)):
        for arm in ("A", "B"):
            for seed in (0, 1, 2):
                rows = sorted([r for r in op["table"] if r["arm"] == arm and r["seed"] == seed and not r["negzero"]
                               and r.get(key) is not None], key=lambda r: r["k"])
                if rows:
                    ax.plot([r["k"] for r in rows], [r[key] for r in rows], "-o", color=ARM[arm], alpha=0.85, ms=4,
                            label=f"{ARM_LABEL[arm]}" if seed == 0 else None)
                z = [r for r in op["table"] if r["arm"] == arm and r["seed"] == seed and r["negzero"] and r.get(key) is not None]
                for r in z:
                    ax.scatter([4], [r[key]], marker="D", s=40, facecolors="none", edgecolors=ARM[arm], zorder=4,
                               label="k = 4, negatives zeroed" if (seed == 0 and arm == "A") else None)
        ax.set_xscale("log", base=2)
        ax.set_xticks([1, 2, 4, 8, 16])
        ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
        if log:
            ax.set_yscale("log")
        ax.set_xlabel("updates per batch k (1 = on-policy)")
        ax.set_ylabel(yl)
    axes[0].legend(fontsize=7.5)
    save(fig, "02_offpolicy_dose", "Off-policy dose: forgetting, move and KL against updates per batch k",
         "A and B at RL LR 3e-5, seeds 0–2 (one line per seed); 300 batches",
         "k = 1: Phase 1 runs; k = 4: W5/A31; k = 2, 8 (16 if R11 added it) and zeroed-negative k = 4: P1.2. Open "
         "diamonds = k = 4 with negative advantages zeroed.", ["results/phase16/offpolicy/offpolicy.json"])


# 3 ─ probe (P1.4)
def fig_probe():
    pb = load("probe/probe16.json")
    if not pb or not pb["rows"]:
        return
    types = ("sft3e-5", "sft1e-4", "rl3e-5")
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.2), sharey=False)
    for ax, t_name in zip(axes, types):
        ys = sorted({r["dir"] for r in pb["rows"] if r["type"] == t_name})
        for i, y in enumerate(ys):
            for j, x in enumerate(("A", "B", "C", "D")):
                vals = [r.get(f"d_{x}") for r in pb["rows"] if r["type"] == t_name and r["dir"] == y and r["t"] == 1
                        and r.get(f"d_{x}") is not None]
                if vals:
                    xs = [i + (j - 1.5) * 0.18] * len(vals)
                    ax.scatter(xs, vals, color=ARM[x], s=16, alpha=0.8, label=f"base {x}" if i == 0 else None)
        rnd = [r for r in pb["random"] if r["type"] == t_name and r["t"] == 1]
        for j, x in enumerate(("A", "B", "C", "D")):
            v = [r.get(f"rand_{x}") for r in rnd if r.get(f"rand_{x}") is not None]
            if v:
                ax.scatter([len(ys) + (j - 1.5) * 0.18] * len(v), v, color=ARM[x], s=16, marker="x")
        ax.set_xticks(list(range(len(ys))) + [len(ys)])
        ax.set_xticklabels([f"d_{y}" for y in ys] + ["random (mean of 8)"])
        ax.set_title(t_name.replace("sft", "SFT ").replace("rl", "RL "), fontsize=10)
        ax.set_ylabel("ΔL(X + d) on val_fwe (nats), t = 1")
        RF.zero(ax)
    axes[0].legend(fontsize=7.5)
    save(fig, "03_probe_shared_directions", "The same update applied to every base model (P1.4)",
         "Each column: one owner's update direction d_Y; dots: each base model X (one per seed), t = 1",
         "B + d forgetting more than C + d and D + d for the same d would mean B's geometry, not its update, causes "
         "the extra forgetting. Crosses: 8-draw random directions at the same norm.", ["results/phase16/probe/probe16.json"])


# 4 ─ quantisation (P1.5)
def fig_quant():
    q = load("quant/quant16.json")
    if not q or not q["rows"]:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    arms = [a for a in ARM if any(r["arm"] == a and r["track"] == "N" for r in q["rows"].values())]
    for i, a in enumerate(arms):
        v = [r["d_val_fwe"] for r in q["rows"].values() if r["arm"] == a and r["track"] == "N" and r["d_val_fwe"] is not None]
        axes[0].scatter([i] * len(v), v, color=ARM[a], s=22)
        if v:
            axes[0].plot([i - 0.25, i + 0.25], [statistics.fmean(v)] * 2, color=RF.INK, lw=1.5)
    axes[0].set_xticks(range(len(arms)))
    axes[0].set_xticklabels([ARM_LABEL[a] for a in arms], rotation=30, ha="right", fontsize=8)
    axes[0].set_ylabel("Δ val_fwe after int4 (nats)")
    pr = load("predictor/predictor.json") or {"theta0": {}}
    for lab, r in q["rows"].items():
        t = pr["theta0"].get(lab)
        if t and r["d_val_fwe"] is not None:
            axes[1].scatter([t["trace"]["estimate"]], [r["d_val_fwe"]], color=ARM.get(r["arm"], "#999"), s=22)
    axes[1].set_xlabel("Hessian trace at θ₀ (val_fwe, L32)")
    axes[1].set_ylabel("Δ val_fwe after int4 (nats)")
    c = q["spearman_vs_trace"].get("d_val_fwe_vs_trace")
    axes[1].set_title(f"Spearman ρ {c:.2f}" if c is not None else "", fontsize=9.5, color=RF.INK2)
    save(fig, "04_quantisation", "4-bit quantisation loss of the pre-fine-tuning models (R13)",
         "Per-row absmax int4 on every linear weight; Δ against the fp16 copy of the same model",
         "Lines: arm means. Paper B's prediction: D ≈ C < B.", ["results/phase16/quant/quant16.json"])


# 5 ─ P1.6: dose–response, forgetting per move against trace
def fig_dose():
    pr = load("predictor/predictor.json")
    if not pr or not pr["theta0"]:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2), sharey=False)
    for ax, (alg, lr, title) in zip(axes, (("SFT", 1e-4, "SFT at LR 1e-4"), ("RL k=1", 3e-5, "RL at LR 3e-5"))):
        for p in pr["points"]:
            if p["alg"] != alg or abs(p["lr"] - lr) > 1e-12 or p.get("trace") is None or "sftseed" in p["run"]:
                continue
            ax.scatter([p["trace"]], [p["dfwe"] / p["norm"] ** 2], color=ARM.get(p["arm"], "#999"), s=24)
        ax.set_xlabel("Hessian trace at θ₀ (val_fwe, L32)")
        ax.set_ylabel("Δ val_fwe / ‖Δθ‖²  (forgetting per squared move)")
        ax.set_title(title, fontsize=10)
    arms = [a for a in ARM if any(p["arm"] == a for p in pr["points"])]
    axes[1].legend(handles=[Line2D([], [], ls="", marker="o", color=ARM[a], label=ARM_LABEL[a]) for a in arms],
                   fontsize=7.5, ncol=2)
    save(fig, "05_dose_response_per_move_vs_trace", "Forgetting per unit move against the curvature the cooldown sets",
         "Every arm and seed with a θ₀ measurement (10 arms × seeds 0–2; A–D and E arms also seeds 3–5)",
         "x: P1.1's Hutchinson trace at θ₀; y: each run's Δ val_fwe / ‖Δθ‖².", ["results/phase16/predictor/predictor.json"])


# 6 ─ P1.6: matched move per arm (SFT) from the logged grids
def fig_matched_arms():
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    for ax, lr in zip(axes, ("3e-5", "1e-4")):
        per = {a: [] for a in ("A", "B", "C", "D")}
        for s in range(6):
            rows = {a: R.sft_rows(s, a, lr)[0] for a in per}
            if any(v is None for k, v in rows.items() if k in ("B", "C")):
                continue
            have = {a: r for a, r in rows.items() if r is not None}
            target = min(r[-1]["update_norm"] for r in have.values())
            for a, r in have.items():
                v = R.interp_at(r, "update_norm", target)
                if v is not None:
                    per[a].append((s, v))
        for i, a in enumerate(per):
            vals = [v for _, v in per[a]]
            ax.scatter([i] * len(vals), vals, color=ARM[a], s=22)
            if vals:
                ax.plot([i - 0.25, i + 0.25], [statistics.fmean(vals)] * 2, color=RF.INK, lw=1.5)
        ax.set_xticks(range(4))
        ax.set_xticklabels([ARM_LABEL[a] for a in per], fontsize=8)
        ax.set_ylabel("Δ val_fwe at the seed's smallest final ‖Δθ‖ (nats)")
        ax.set_title(f"SFT at LR {lr} (W2 seeds 0–2, W2y + P1.0 seeds 3–5)", fontsize=10)
    save(fig, "06_matched_move_by_arm_sft", "SFT forgetting of every arm at a matched move",
         "Per seed: each arm read on its 25-step eval grid at the smallest step-300 ‖Δθ‖ among that seed's arms",
         "robust.interp_at on the logged update_norm grid (first crossing). Lines: means over seeds.",
         ["results/phase15/w2*/", "results/phase16/sft/"])


def main():
    for f in (fig_central, fig_offpolicy, fig_probe, fig_quant, fig_dose, fig_matched_arms):
        try:
            f()
        except Exception as exc:  # a figure whose data is not there yet is skipped, never faked
            print(f"{f.__name__}: skipped ({type(exc).__name__}: {exc})")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "index.json").write_text(json.dumps(INDEX, indent=1) + "\n")
    print(json.dumps([i["file"] for i in INDEX]))


if __name__ == "__main__":
    main()
