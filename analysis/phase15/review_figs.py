"""Figures for the Phase 1.5 review pack (docs/phase15/review/), from committed results only.

    .venv/bin/pip install matplotlib            # analysis-only dependency
    .venv/bin/python -m analysis.phase15.review_figs   # -> analysis/phase15/fig/review/*.png + index.json

Every plotted value is read from results/ (results/phase15/robust/robust.json and the per-run eval.jsonl /
steps.jsonl / loss.json files, through analysis/phase15/robust.py's loaders). Nothing is simulated or smoothed.
Palette: the reference categorical slots in fixed order — B blue, C orange, A aqua, D yellow (D only in line charts);
ordered quantities (cooldown fraction, probe step t, RL LR) on one blue ramp; text in ink colours; every series is in a
legend. index.json lists each figure with its title, caption and the files it reads.
"""
import json
from pathlib import Path
import statistics
import subprocess

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from analysis.phase15 import decide as D  # noqa: E402
from analysis.phase15 import robust as R  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results/phase15"
OUT = ROOT / "analysis/phase15/fig/review"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
ARM = {"B": "#257de0", "C": "#f47230", "A": "#00b894", "D": "#f2a600"}
ARM_NAME = {"A": "A: no cooldown (0.8B tokens)", "B": "B: LR cooldown", "C": "C: constant LR",
            "D": "D: average of C's snapshots"}
RAMP6 = ["#84b9f3", "#519ced", "#257de0", "#2370cd", "#1757ac", "#0e3d7e"]  # blue 250 → 700 (ordinal)
INDEX = []

plt.rcParams.update({
    "font.size": 9.5, "axes.titlesize": 10.5, "axes.titlecolor": INK, "axes.labelcolor": INK2,
    "axes.edgecolor": AXIS, "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.8,
    "legend.frameon": False, "legend.fontsize": 8.5, "figure.dpi": 150, "savefig.dpi": 150,
    "axes.axisbelow": True, "text.color": INK})


def save(fig, name, title, subtitle, caption, sources):
    h = fig.get_size_inches()[1]
    fig.suptitle(title, x=0.01, y=1 - 0.06 / h, ha="left", va="top", fontsize=12.5, color=INK, weight="bold")
    fig.text(0.01, 1 - 0.34 / h, subtitle, ha="left", va="top", fontsize=9, color=INK2)
    fig.tight_layout(rect=[0, 0, 1, 1 - 0.62 / h])
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.png", facecolor="white")
    plt.close(fig)
    INDEX.append({"file": f"analysis/phase15/fig/review/{name}.png", "title": title, "caption": caption,
                  "sources": sources})


def logx(ax, ticks):
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(matplotlib.ticker.FixedLocator(ticks))
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())


def zero(ax):
    ax.axhline(0, color=AXIS, lw=1, zorder=1)


def mean_ci(ax, x, st, color, label=None, w=0.0):
    if st.get("n", 0) < 2:
        return
    lo, hi = st["ci95"]
    ax.errorbar([x], [st["mean"]], yerr=[[st["mean"] - lo], [hi - st["mean"]]], fmt="o", color=color, ms=7,
                capsize=4, lw=1.6, zorder=4, label=label, mec="white", mew=1.2)


def robust_json():
    return json.loads((RES / "robust/robust.json").read_text())


# 1 ─ headline: B − C forgetting at a matched move, against the size of the move
def fig_headline():
    rb = robust_json()
    s, r = rb["sft"], rb["rl"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.4))
    for lr in R.SFT_LRS:
        per = s[lr]["per_seed"]
        xs = [p["norm_star"] for p in per]
        a1.scatter(xs, [p["matched_norm"] for p in per], s=22, color=INK2, alpha=0.55, zorder=3,
                   label="one pretraining seed" if lr == R.SFT_LRS[0] else None)
        mean_ci(a1, statistics.mean(xs), s[lr]["matched_norm"], ARM["B"], "mean ± 95% CI" if lr == R.SFT_LRS[0] else None)
        a1.annotate(f"SFT LR {lr}", (statistics.mean(xs), s[lr]["matched_norm"]["ci95"][1]), textcoords="offset points",
                    xytext=(0, 7), ha="center", fontsize=8, color=INK)
    logx(a1, [3, 5, 7, 10, 15, 20])
    zero(a1)
    a1.set_xlabel("matched update norm ‖Δθ‖* (min of B's and C's step-300 norm)")
    a1.set_ylabel("B − C Δ val_fwe at matched ‖Δθ‖ (nats)")
    a1.set_title("SFT (Track N, 6 pretraining seeds at every LR)")
    a1.legend(loc="upper left")
    groups = [("A33.1: B 1e-5 vs C 7e-6", r["small_move"]), ("A32.2: B 3e-5 vs C 2.6e-5", r["matched_direct"]),
              ("A33.2: B 1e-4 vs C at B's norm", r["matched_norm_1e-4"])]
    for i, (lab, g) in enumerate(groups):
        per = [p for p in g["per_seed"] if p.get("diff") is not None]
        xs = [p["norm_B"] for p in per]
        a2.scatter(xs, [p["diff"] for p in per], s=22, color=INK2, alpha=0.55, zorder=3,
                   label="one pretraining seed" if i == 0 else None)
        mean_ci(a2, statistics.mean(xs), g, ARM["B"], "mean ± 95% CI" if i == 0 else None)
        a2.annotate(lab, (statistics.mean(xs), g["ci95"][1]), textcoords="offset points", xytext=(0, 7),
                    ha="right" if i == 2 else "center", fontsize=8, color=INK)
    logx(a2, [1.5, 2, 3, 4, 6, 10])
    zero(a2)
    a2.set_xlabel("B's step-300 RL update norm ‖Δθ‖")
    a2.set_ylabel("B − C Δ val_fwe at matched move (nats)")
    a2.set_title("RL (Dr. GRPO, 300 steps, 6 pretraining seeds)")
    a2.legend(loc="upper left")
    save(fig, "01_headline_matched_move", "Cooled-down B forgets more than constant-LR C once the move is matched",
         "Positive = B forgets more. Grey dots: one pretraining seed each; blue: mean ± 95% CI (t, df = n − 1).",
         "B − C forgetting (Δ val_fwe, held-out FineWeb-Edu loss) when both arms have moved the same distance in weight "
         "space, against that distance. Left: SFT at four LRs (interpolated on each run's 25-step eval grid, A29.1). "
         "Right: RL at three move sizes (A33.1 and A32.2 direct matches; A33.2 C interpolated between its 3e-5 and "
         "1e-4 finals). The effect grows with the move under both methods.",
         ["results/phase15/robust/robust.json"])


# 2 ─ the three SFT statistics side by side (G3 read matched accuracy)
def fig_sft_three_stats():
    s = robust_json()["sft"]
    keys = [("matched_norm", "matched\n‖Δθ‖\n(A29.1)"), ("matched_steps", "matched\nsteps\n(A28.1)"),
            ("matched_acc", "matched\naccuracy\n(G3)")]
    fig, axes = plt.subplots(1, 4, figsize=(12, 4), sharey=False)
    for ax, lr in zip(axes, R.SFT_LRS):
        per = s[lr]["per_seed"]
        for i, (k, lab) in enumerate(keys):
            ys = [p[k] for p in per if p[k] is not None]
            ax.scatter([i + (j - 2.5) * 0.05 for j in range(len(ys))], ys, s=18, color=INK2, alpha=0.6, zorder=3)
            mean_ci(ax, i + 0.3, s[lr][k], ARM["B"])
        ax.set_xticks(range(3), [k[1] for k in keys], fontsize=8)
        ax.set_xlim(-0.5, 2.7)
        zero(ax)
        ax.set_title(f"SFT LR {lr} (n = {len(per)})")
    axes[0].set_ylabel("B − C Δ val_fwe (nats)")
    save(fig, "02_sft_three_statistics", "The SFT result depends on where B and C are compared",
         "Per LR: each pretraining seed (grey) and mean ± 95% CI (blue) of B − C Δ val_fwe under three matchings.",
         "G3 compared B and C at matched in-distribution accuracy (right column of each panel), which reads B after few "
         "SFT steps because B starts near C's final accuracy. At matched update norm (left column) or matched steps "
         "(middle) B forgets more at every LR above 3e-5.",
         ["results/phase15/robust/robust.json"])


# 3 ─ SFT trajectories: Δ val_fwe against update norm, B and C, per seed (the interpolation behind figure 1)
def fig_sft_trajectories(lr):
    fig, axes = plt.subplots(2, 3, figsize=(11.5, 6.2))
    for s_, ax in zip(range(6), axes.flat):
        rows = {a: R.sft_rows(s_, a, lr)[0] for a in ("B", "C")}
        if not all(rows.values()):
            ax.set_title(f"seed {s_}: not run")
            continue
        for a, rr in rows.items():
            ax.plot([x["update_norm"] for x in rr], [x["loss_val_fwe"] - rr[0]["loss_val_fwe"] for x in rr],
                    color=ARM[a], marker="o", ms=2.5, label=ARM_NAME[a])
        star = min(rows["B"][-1]["update_norm"], rows["C"][-1]["update_norm"])
        ax.axvline(star, color=INK2, ls="--", lw=1)
        for a, rr in rows.items():
            y = R.interp_at(rr, "update_norm", star)
            ax.scatter([star], [y], color=ARM[a], s=40, zorder=5, edgecolor="white", linewidth=1.2)
        zero(ax)
        ax.set_title(f"seed {s_}")
        ax.set_xlabel("‖Δθ‖ (25-step eval grid)")
        ax.set_ylabel("Δ val_fwe (nats)")
    axes.flat[0].legend(loc="upper left")
    save(fig, f"03_sft_trajectories_lr{lr}", f"SFT at LR {lr}: forgetting against distance moved, per seed",
         "Dashed line: matched norm ‖Δθ‖* = min of the two step-300 norms; dots: each arm's Δ val_fwe read there.",
         f"Each line is one SFT run (300 steps, eval every 25). At the same ‖Δθ‖ the cooled-down B (blue) sits above "
         f"the constant-LR C (orange) when the dots separate; the vertical gap at the dashed line is the per-seed "
         f"value plotted in figure 1.",
         [f"results/phase15/w2*/p15-w2*-n-s*-{{B,C}}-lr{lr}/run/eval.jsonl"])


# 4 ─ SFT: forgetting against accuracy (what G3 reads)
def fig_sft_vs_acc(lr):
    fig, axes = plt.subplots(2, 3, figsize=(11.5, 6.2))
    for s_, ax in zip(range(6), axes.flat):
        rows = {a: R.sft_rows(s_, a, lr)[0] for a in ("B", "C")}
        if not all(rows.values()):
            ax.set_title(f"seed {s_}: not run")
            continue
        for a, rr in rows.items():
            ax.plot([x["pass1"] for x in rr], [x["loss_val_fwe"] - rr[0]["loss_val_fwe"] for x in rr], color=ARM[a],
                    marker="o", ms=2.5, label=ARM_NAME[a])
            ax.scatter([rr[0]["pass1"]], [0], color=ARM[a], s=45, marker="s", zorder=5, edgecolor="white")
        a_star = min(rows["B"][-1]["pass1"], rows["C"][-1]["pass1"])
        ax.axvline(a_star, color=INK2, ls="--", lw=1)
        zero(ax)
        ax.set_title(f"seed {s_}")
        ax.set_xlabel("in-distribution pass@1")
        ax.set_ylabel("Δ val_fwe (nats)")
    axes.flat[0].legend(loc="upper left")
    save(fig, f"04_sft_forgetting_vs_accuracy_lr{lr}", f"SFT at LR {lr}: forgetting against accuracy (G3's view)",
         "Squares: step 0. Dashed line: G3's matched accuracy a* = min of the two step-300 pass@1.",
         "B starts much nearer a* than C, so G3 reads B early in its run and C at its end; this is why G3's statistic "
         "differs from the matched-norm one.",
         [f"results/phase15/w2*/p15-w2*-n-s*-{{B,C}}-lr{lr}/run/eval.jsonl"])


# 5 ─ SFT learning curves, all four arms (W2)
def fig_sft_curves():
    lrs = ("1e-5", "3e-5", "1e-4")
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=True)
    for ax, lr in zip(axes, lrs):
        for a in ("A", "B", "C", "D"):
            runs = [R.sft_rows(s_, a, lr)[0] for s_ in range(3)]
            runs = [x for x in runs if x]
            for rr in runs:
                ax.plot([x["step"] for x in rr], [x["pass1"] for x in rr], color=ARM[a], lw=0.8, alpha=0.35)
            if runs:
                steps = [x["step"] for x in runs[0]]
                ax.plot(steps, [statistics.mean(rr[i]["pass1"] for rr in runs) for i in range(len(steps))],
                        color=ARM[a], label=f"{ARM_NAME[a]} (n = {len(runs)})")
        ax.set_title(f"SFT LR {lr}")
        ax.set_xlabel("SFT step")
    axes[0].set_ylabel("in-distribution pass@1")
    axes[0].legend(loc="lower right")
    save(fig, "05_sft_learning_curves", "W2: SFT learning curves, seeds 0–2",
         "Thin: one pretraining seed; thick: seed mean.",
         "pass@1 on 512 held-out problems (8 samples) during SFT. B and D start highest; A starts lowest (it has seen "
         "0.2B fewer tokens).", ["results/phase15/w2/*/run/eval.jsonl"])


def rl_point(name, meas):
    return R.rl_norm(name), meas.get(name)


def rl_points(seed):
    """arm -> sorted [(norm, Δ val_fwe, LR label)] for every Track N RL final of this seed that W1/W1b/W1c measured."""
    meas = R.rl_runs()
    out = {"B": [], "C": []}
    for lr, lab in ((1e-5, "1e-5"), (3e-5, "3e-5"), (1e-4, "1e-4")):
        for a in ("B", "C"):
            n, f = rl_point(R.rl_name(seed, a, lr), meas)
            if n is not None and f is not None:
                out[a].append((n, f, lab))
    for lab in ("7e-6", "2.6e-5"):
        name = f"rl-p15-w6m-n-s{seed}-C-lr{lab}"
        n, f = R.rl_norm(name), R._w6m_delta(name)
        if n is not None and f is not None:
            out["C"].append((n, f, lab))
    return {a: sorted(v) for a, v in out.items()}


# 6 ─ RL: forgetting against distance moved, B and C, per seed
def fig_rl_move(zoom):
    fig, axes = plt.subplots(2, 3, figsize=(11.5, 6.2))
    for s_, ax in zip(range(6), axes.flat):
        pts = rl_points(s_)
        for a, v in pts.items():
            v = [p for p in v if not zoom or p[0] <= 5]
            ax.plot([p[0] for p in v], [p[1] for p in v], color=ARM[a], marker="o", ms=4, label=ARM_NAME[a])
            for j, (n, f, lab) in enumerate(v):
                ax.annotate(lab, (n, f), textcoords="offset points", fontsize=6.5, color=INK2,
                            xytext=(4, 5) if a == "B" else ((-4, -11) if j % 2 else (4, -11)),
                            ha="left" if a == "B" or not j % 2 else "right")
        zero(ax)
        if not zoom:
            logx(ax, [1.5, 2, 3, 4, 6, 10])
        ax.set_title(f"seed {s_}")
        ax.set_xlabel("step-300 RL update norm ‖Δθ‖")
        ax.set_ylabel("Δ val_fwe (nats)")
    axes.flat[0].legend(loc="upper left")
    name = "07_rl_forgetting_vs_move_zoom" if zoom else "06_rl_forgetting_vs_move"
    save(fig, name, "RL: forgetting against distance moved, per seed" + (" (‖Δθ‖ ≤ 5)" if zoom else ""),
         "Each dot is one 300-step RL final, labelled with its RL LR. C's 7e-6 and 2.6e-5 runs were chosen to match "
         "B's norm (A33.1, A32.2).",
         "At the same RL LR the constant-LR C moves further than B, so matched-LR comparisons mix two effects. Read "
         "vertically at a fixed ‖Δθ‖: B's line lies above C's.",
         ["results/phase15/w1/w1_table.json", "results/phase15/w1b", "results/phase15/w1c", "results/phase15/w6m",
          "steps.jsonl of each run (update_norm at step 300)"])


def eval_rows(path):
    p = Path(path)
    return D.read_jsonl(p) if p.exists() else None


# 8 ─ RL learning curves to 1,500 (W3c seeds 0–2, W6 seeds 3–5)
def fig_rl_curves():
    fig, axes = plt.subplots(2, 3, figsize=(11.5, 6.2), sharey=True)
    for s_, ax in zip(range(6), axes.flat):
        if s_ <= 2:
            runs = {"A": f"w3c/rl-p15-w3c-n-s{s_}-A-lr3e-5", "B": f"w3c/rl-p15-w3c-n-s{s_}-B-lr1e-5",
                    "C": f"w3c/rl-p15-w3c-n-s{s_}-C-lr3e-5"}
        else:
            runs = {"B": f"w6/rl-p15-w6-n-s{s_}-B-lr1e-5", "C": f"w6/rl-p15-w6-n-s{s_}-C-lr3e-5",
                    "D": f"w6/rl-p15-w6-n-s{s_}-D-lr3e-5"}
        for a, rel in runs.items():
            rr = eval_rows(RES / rel / "eval.jsonl")
            if rr:
                ax.plot([x["step"] for x in rr], [x["pass1"] for x in rr], color=ARM[a], lw=1.4, label=ARM_NAME[a])
        ax.set_title(f"seed {s_} ({'W3c' if s_ <= 2 else 'W6'})")
        ax.set_xlabel("RL step")
        ax.set_ylabel("pass@1")
        ax.legend(loc="lower right", fontsize=7)
    save(fig, "08_rl_learning_curves", "RL to saturation: pass@1 against RL step",
         "Each arm at its RL LR pick (A 3e-5, B 1e-5, C 3e-5, D 3e-5); runs stop at the 1,500 cap (R1); D to 300.",
         "The arms converge to similar pass@1 by the 1,500 cap (G4: PASS). B starts highest; the plasticity question "
         "is whether A or C catch up faster.", ["results/phase15/w3c/*/eval.jsonl", "results/phase15/w6/*/eval.jsonl"])


# 9 ─ W1: RL forgetting by arm and RL LR
def fig_w1():
    w = json.loads((RES / "w1/w1_table.json").read_text())
    runs = [r for r in w["runs"] if r["set"] == "n" and r.get("d_val_fwe") is not None]
    fig, ax = plt.subplots(figsize=(8, 4.4))
    for a in ("A", "B", "C", "D"):
        rr = [r for r in runs if r["arm"] == a]
        lrs = sorted({r["lr"] for r in rr})
        if not lrs:
            continue
        for r in rr:
            ax.scatter(r["lr"], r["d_val_fwe"], color=ARM[a], s=14, alpha=0.5, zorder=3)
        ax.plot(lrs, [statistics.mean(r["d_val_fwe"] for r in rr if r["lr"] == lr) for lr in lrs], color=ARM[a],
                marker="o", label=ARM_NAME[a])
    logx(ax, [3e-6, 1e-5, 3e-5, 1e-4])
    zero(ax)
    ax.set_xlabel("RL LR")
    ax.set_ylabel("Δ val_fwe after 300 RL steps (nats)")
    ax.legend(loc="upper left")
    save(fig, "09_w1_rl_forgetting_by_lr", "W1: RL forgetting by arm and RL LR (seeds 0–2)",
         "Dots: one seed; lines: seed mean.", "Forgetting rises steeply with the RL LR for every arm. G2 compared each "
         "arm at its own LR pick (B's pick is the lowest), which is why the matched comparisons were added.",
         ["results/phase15/w1/w1_table.json"])


# 10 ─ R5 equivalence on six seeds
def fig_r5():
    t = json.loads((RES / "r5/r5_table.json").read_text())
    fig, ax = plt.subplots(figsize=(8, 3.6))
    for i, k in enumerate(("C-B", "D-B")):
        v = t[k]
        ax.scatter(v["per_seed"], [i + 0.12] * len(v["per_seed"]), color=INK2, s=20, alpha=0.6, zorder=3,
                   label="one pretraining seed" if i == 0 else None)
        lo, hi = v["ci90"]
        ax.errorbar([v["mean"]], [i], xerr=[[v["mean"] - lo], [hi - v["mean"]]], fmt="o", color=ARM["B"], capsize=4,
                    ms=7, label="mean ± 90% CI (TOST)" if i == 0 else None)
        ax.annotate(f"{k.replace('-', ' − ')} at step {v['step']}: {v['outcome']}", (hi, i), textcoords="offset points",
                    xytext=(8, -3), fontsize=8)
    m = t["C-B"]["margin"]
    for x in (-m, m):
        ax.axvline(x, color=INK2, ls="--", lw=1)
    ax.axvline(0, color=AXIS, lw=1)
    ax.set_yticks([0, 1], ["C − B", "D − B"])
    ax.set_ylim(-0.6, 1.6)
    ax.set_xlabel("final pass@1 difference")
    ax.legend(loc="upper left", fontsize=7.5)
    save(fig, "10_r5_equivalence", "R5: final pass@1 of C and D against B, six seeds",
         f"Dashed: the pre-registered equivalence margin ±{m}.",
         "Equivalent when the 90% CI lies inside the margin (TOST at 5%). C − B is read at the 1,500 cap, D − B at "
         "step 300.", ["results/phase15/r5/r5_table.json"])


# 11 ─ dose mediation (A27): final pass@1 against cooldown fraction and against pre-RL pass@1
def fig_mediation():
    m = json.loads((RES / "mediation/mediation36.json").read_text())
    doses = sorted({p["dose"] for p in m["3e-05"]["points"]})
    col = dict(zip(doses, RAMP6))
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.4))
    for row, lr in zip(axes, ("3e-05", "1e-05")):
        pts = m[lr]["points"]
        for s_ in sorted({p["seed"] for p in pts}):
            sp = sorted([p for p in pts if p["seed"] == s_], key=lambda p: p["dose"])
            row[0].plot([p["dose"] for p in sp], [p["final"] for p in sp], color=INK2, lw=0.8, alpha=0.5, marker="o",
                        ms=3)
        row[0].plot(doses, [statistics.mean(p["final"] for p in pts if p["dose"] == d) for d in doses],
                    color=ARM["B"], marker="o", label="mean over seeds")
        row[0].set_xlabel("cooldown fraction of the last 0.2B tokens (0 = C, 1 = B)")
        row[0].set_ylabel("pass@1 after 300 RL steps")
        st = m[lr]["stratified"]
        row[0].set_title(f"RL LR {lr}: within-seed ρ {st['rho_dose_within_seed']:+.2f} (perm p "
                         f"{st['p_perm_within_seed']:.3f}); pooled ρ {m[lr]['raw_spearman']['rho']:+.2f}")
        row[0].legend(loc="lower right")
        for d in doses:
            dp = [p for p in pts if p["dose"] == d]
            row[1].scatter([p["pre_pass1"] for p in dp], [p["final"] for p in dp], color=col[d], s=26,
                           label=f"dose {d:g}", edgecolor="white", linewidth=0.6, zorder=3)
        row[1].set_xlabel("pre-RL pass@1")
        row[1].set_ylabel("pass@1 after 300 RL steps")
        row[1].set_title(f"given pre-RL pass@1 (seed-stratified): ρ {st['rho_dose_resid']:+.2f}, "
                         f"perm p {st['p_perm_resid']:.3f}")
        row[1].legend(loc="lower right", fontsize=7, ncol=2)
    save(fig, "11_dose_mediation", "Dose mediation: does more cooldown help RL beyond where the model starts?",
         "36 points per RL LR (6 cooldown doses × 6 pretraining seeds). Grey lines: one seed.",
         "Left: final pass@1 rises with the cooldown fraction. Right: the same points against pre-RL pass@1; the "
         "seed-stratified test (A29.4) asks whether dose still predicts the final once pre-RL pass@1 is accounted for.",
         ["results/phase15/mediation/mediation36.json"])


# 12 ─ same-direction probe (A30)
def fig_probe():
    p = json.loads((RES / "probe/probe.json").read_text())
    fig, ax = plt.subplots(figsize=(8.5, 4))
    series = [("cross_0.5", "t = 0.5", RAMP6[0]), ("cross_1", "t = 1", RAMP6[2]), ("cross_2", "t = 2", RAMP6[5]),
              ("random", "random direction", INK2)]
    for j, (k, lab, c) in enumerate(series):
        xs = [r["seed"] + (j - 1.5) * 0.12 for r in p["rows"]]
        ax.scatter(xs, [r[k]["R"] for r in p["rows"]], color=c, s=30, label=lab, zorder=3, edgecolor="white",
                   linewidth=0.6)
    ax.axhline(1, color=AXIS, lw=1)
    ax.axhline(1.5, color=INK2, ls="--", lw=1)
    ax.annotate("A30's cut R = 1.5", (5.4, 1.5), textcoords="offset points", xytext=(0, 4), fontsize=7.5, ha="right")
    ax.set_xticks(range(6), [f"seed {r['seed']}" for r in p["rows"]])
    ax.set_ylabel("R = ΔL(B + t·dC) / ΔL(C + t·dB)")
    ax.legend(loc="lower left", ncol=4, fontsize=7.5)
    save(fig, "12_probe_ratios", f"Same-direction probe (A30): {p['reading']}",
         "R > 1: moving B along C's own SFT update raises its loss more than the reverse.",
         "Each SFT update (dB, dC at 3e-4) is applied to the other model; R compares the loss rises. The random-"
         "direction control should sit at 1; its spread (one value at −3.7) shows how noisy the ratio is.",
         ["results/phase15/probe/probe.json"])


# 13 ─ Track S SFT (A32.1)
def fig_track_s():
    ts = robust_json()["sft"]["track_s"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, k, lab in ((axes[0], "loss_val_fwe", "fwe"), (axes[1], "loss_val_mix", "mix")):
        for i, (lr, v) in enumerate(ts.items()):
            ys = [p[k] for p in v["per_seed"] if p[k] is not None]
            ax.scatter([i - 0.1 + 0.1 * j for j in range(len(ys))], ys, color=INK2, s=20, alpha=0.6, zorder=3,
                       label="one SFT seed" if i == 0 else None)
            mean_ci(ax, i + 0.25, v[lab], ARM["B"], "mean ± 95% CI" if i == 0 else None)
        ax.set_xticks(range(len(ts)), [f"SFT LR {lr}" for lr in ts])
        zero(ax)
        ax.set_ylabel(f"B_S − C_S Δ val_{lab} (nats)")
        ax.legend(loc="upper left", fontsize=7.5)
    axes[0].set_title("held-out FineWeb-Edu")
    axes[1].set_title("pretraining mix")
    save(fig, "13_track_s_sft", "Second model family (Track S, SmolLM2-135M): B_S − C_S at matched update norm",
         "One pretraining seed; the three points per LR are SFT data-order seeds (within-model variation only).",
         "Same direction as Track N at 3e-5 and 1e-4, about a tenth of its size.", ["results/phase15/robust/robust.json"])


# 14 ─ Track S RL curves (W7)
def fig_w7():
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    for a, lr in (("A", "3e-5"), ("B", "1e-5"), ("C", "3e-5"), ("D", "3e-5")):
        for k, suf in enumerate(("", "-rlseed1", "-rlseed2")):
            rr = eval_rows(RES / f"w7/rl-p15-w7-s-{a}-lr{lr}{suf}/eval.jsonl")
            if rr:
                ax.plot([x["step"] for x in rr], [x["pass1"] for x in rr], color=ARM[a], lw=1.6 if k == 0 else 0.8,
                        alpha=1 if k == 0 else 0.5, label=f"{ARM_NAME[a]} (RL LR {lr})" if k == 0 else None)
    ax.set_xlabel("RL step")
    ax.set_ylabel("pass@1")
    ax.legend(loc="lower right")
    save(fig, "14_w7_track_s_rl", "W7: Track S RL curves (SmolLM2-135M at its real batch)",
         "Thick: RL seed 0; thin: RL seeds 1–2 (A_S and B_S only).",
         "A_S − B_S has the same sign as Track N; C_S − B_S and D_S − B_S are within Track S's RL-seed noise.",
         ["results/phase15/w7/rl-p15-w7-s-*/eval.jsonl"])


# 15 ─ absolute val_fwe before and after SFT (the size context)
def fig_abs_fwe():
    s = robust_json()["sft"]
    fig, axes = plt.subplots(1, 4, figsize=(12, 4), sharey=True)
    for ax, lr in zip(axes, R.SFT_LRS):
        for p in s[lr]["per_seed"]:
            for a in ("B", "C"):
                ax.plot([0, 300], [p[f"val_fwe_0_{a}"], p[f"val_fwe_300_{a}"]], color=ARM[a], marker="o", ms=3,
                        lw=1, alpha=0.8, label=ARM_NAME[a] if p["seed"] == 0 else None)
        ax.set_xticks([0, 300])
        ax.set_xlabel("SFT step")
        ax.set_title(f"SFT LR {lr}")
    axes[0].set_ylabel("val_fwe (nats, absolute)")
    axes[0].legend(loc="upper left")
    save(fig, "15_absolute_val_fwe", "Size context: B's held-out loss stays below C's after every SFT run",
         "One line per pretraining seed and arm: val_fwe at SFT step 0 and step 300.",
         "B starts with lower held-out loss than C (cooldown) and is still lower after SFT; the B − C forgetting "
         "differences in figure 1 are small next to this gap.", ["results/phase15/robust/robust.json"])


# 16 ─ W5 / A31: off-policy k = 1 → k = 4 at matched RL LR
def fig_w5():
    w = robust_json()["rl"]["w5_matched_lr"]
    fig, ax = plt.subplots(figsize=(7.5, 4))
    for x in w["per_seed"]:
        for a in ("A", "B"):
            v = x[a]
            if v["k1"] is not None and v["k4"] is not None:
                ax.plot([1, 4], [v["k1"], v["k4"]], color=ARM[a], marker="o", alpha=0.85,
                        label=ARM_NAME[a] if x["seed"] == 0 else None)
                ax.annotate(f"s{x['seed']}", (4, v["k4"]), textcoords="offset points", xytext=(5, -3), fontsize=7,
                            color=INK2)
    ax.set_xticks([1, 4], ["k = 1 (on-policy)", "k = 4"])
    ax.set_xlim(0.6, 4.6)
    ax.set_ylabel("Δ val_fwe after 300 RL steps (nats)")
    ax.legend(loc="upper left")
    save(fig, "16_w5_offpolicy", "W5 at matched RL LR 3e-5 (A31): off-policy updates and forgetting",
         f"k = updates per batch of rollouts (more off-policy). Reading (A31): {w['reading']}.",
         "Both arms' forgetting rises about 30-fold from k = 1 to k = 4; B's rise exceeds A's on 2 of 3 seeds.",
         ["results/phase15/robust/robust.json"])


# 17 ─ spend by wave
def fig_spend():
    led = json.loads((RES / "spend/ledger.json").read_text())
    pw = led["per_wave"]
    items = sorted(((k, v["usd"]) for k, v in pw.items()), key=lambda t: t[1])
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    ax.barh([k for k, _ in items], [v for _, v in items], color=ARM["B"], height=0.7)
    for i, (_, v) in enumerate(items):
        ax.annotate(f"${v:.2f}", (v, i), textcoords="offset points", xytext=(4, -3), fontsize=7.5)
    ax.set_xlabel("USD (attributed GPU time, Azure Spot / Low Priority retail)")
    ax.grid(axis="y", visible=False)
    save(fig, "17_spend_by_wave", f"Spend by wave: ≈ ${led['total_attributed_usd']:.2f} attributed in total",
         "Job time only; idle VM time, disks and storage are not included. Kaggle and Colab: $0.",
         "From the queue log and Azure ML run times (analysis/phase15/spend.py).", ["results/phase15/spend/ledger.json"])


def convert_svgs():
    """The three report figures (analysis/phase15/figures.py, SVG) as PNG for Notion."""
    for name in ("sft_vs_rl", "w1_forgetting_by_lr", "w3c_saturation"):
        src = ROOT / f"analysis/phase15/fig/{name}.svg"
        if src.exists():
            dst = OUT / f"report_{name}.png"
            subprocess.run(["rsvg-convert", "-z", "1.6", "-b", "white", "-o", str(dst), str(src)], check=True)
            INDEX.append({"file": f"analysis/phase15/fig/review/report_{name}.png", "title": f"Report figure {name}",
                          "caption": f"PNG of analysis/phase15/fig/{name}.svg (analysis/phase15/figures.py).",
                          "sources": [f"analysis/phase15/fig/{name}.svg"]})


def main():
    fig_headline()
    fig_sft_three_stats()
    for lr in R.SFT_LRS:
        fig_sft_trajectories(lr)
    for lr in ("3e-5", "1e-4"):
        fig_sft_vs_acc(lr)
    fig_sft_curves()
    fig_rl_move(False)
    fig_rl_move(True)
    fig_rl_curves()
    fig_w1()
    fig_r5()
    fig_mediation()
    fig_probe()
    fig_track_s()
    fig_w7()
    fig_abs_fwe()
    fig_w5()
    fig_spend()
    convert_svgs()
    (OUT / "index.json").write_text(json.dumps(INDEX, indent=1, ensure_ascii=False) + "\n")
    print(f"{len(INDEX)} figures -> {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
