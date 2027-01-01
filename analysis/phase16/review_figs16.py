"""Figures for the Phase 1.6 review packs (docs/phase16/review/), from committed results only.

    .venv/bin/python -m analysis.phase16.review_figs16      # -> analysis/phase16/fig/review/*.png + index.json

Adds to analysis/phase16/figs.py (Part 1's six figures): Paper C's learning curves, gap curves, per-seed panels,
the X1 set per task, D against B, step 300 against 1,500 (P3.4), RL dynamics, and three more P1.2 figures. Every
plotted value is read from a run's eval.jsonl / steps.jsonl or from the analysis JSONs (results/phase16/paperc,
results/phase16/offpolicy). Nothing is simulated or smoothed; a seed mean is drawn only on the steps every seed has.
Palette as the Phase 1.5 review figures (validated there): B blue, C orange, A aqua, D yellow; per-seed lines thin and
light, seed means thick; every series in a legend.
"""
import json
import math
from pathlib import Path
import statistics

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from analysis.phase15 import decide as D  # noqa: E402
from analysis.phase15 import review_figs as RF  # noqa: E402  (palette, rcParams)
from analysis.phase16 import paperc as PC  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results/phase16"
OUT = ROOT / "analysis/phase16/fig/review"
INDEX = []
ARM = RF.ARM
NAME = {"A": "A no cooldown", "B": "B cooldown", "C": "C constant LR", "D": "D merge of C's snapshots"}
PAIR = {"B-A": "B − A", "C-A": "C − A", "B-C": "B − C", "D-B": "D − B"}
PAIR_COLOR = {"B-A": ARM["B"], "C-A": ARM["C"], "B-C": "#4d4d4d", "D-B": ARM["D"]}


def save(fig, name, title, subtitle, caption, sources):
    h = fig.get_size_inches()[1]
    fig.suptitle(title, x=0.01, y=1 - 0.06 / h, ha="left", va="top", fontsize=12.5, color=RF.INK, weight="bold")
    fig.text(0.01, 1 - 0.34 / h, subtitle, ha="left", va="top", fontsize=9, color=RF.INK2)
    fig.tight_layout(rect=[0, 0, 1, 1 - 0.62 / h])
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.png", facecolor="white")
    plt.close(fig)
    INDEX.append({"file": f"analysis/phase16/fig/review/{name}.png", "title": title, "caption": caption,
                  "sources": sources})


def jl(path):
    p = Path(path)
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def curve(run, key="pass1", task=None):
    out = {}
    for r in jl(Path(run) / "eval.jsonl"):
        v = r.get("by_task", {}).get(task, {}).get(key) if task else r.get(key)
        if v is not None:
            out[int(r["step"])] = float(v)
    return out


def step_series(run, key):
    return {int(r["step"]): float(r[key]) for r in jl(Path(run) / "steps.jsonl") if r.get(key) is not None}


def mean_on_common(curves):
    common = sorted(set.intersection(*(set(c) for c in curves))) if curves else []
    return common, [statistics.fmean(c[s] for c in curves) for s in common]


def seeds_of(fn, seeds):
    return [s for s in seeds if all((Path(r) / "eval.jsonl").exists() for r in fn(s).values())]


def arm_curves(ax, runs_by_arm, key="pass1", task=None, xmax=None, thin=True):
    for arm, runs in runs_by_arm.items():
        cs = [curve(r, key, task) for r in runs]
        cs = [c for c in cs if c]
        if not cs:
            continue
        if thin:
            for c in cs:
                xs = sorted(s for s in c if xmax is None or s <= xmax)
                ax.plot(xs, [c[s] for s in xs], color=ARM[arm], lw=0.7, alpha=0.35, zorder=2)
        xs, ys = mean_on_common(cs)
        keep = [i for i, s in enumerate(xs) if xmax is None or s <= xmax]
        ax.plot([xs[i] for i in keep], [ys[i] for i in keep], color=ARM[arm], lw=2.2, zorder=3,
                label=f"{NAME[arm]} (mean of {len(cs)})")


def boundaries(ax, upto=1500):
    for b in PC.BOUNDARIES:
        if b <= upto:
            ax.axvline(b, color=RF.AXIS, lw=0.8, ls=(0, (3, 3)), zorder=1)


def gap_panel(ax, runs_fn, seeds, pair, xmax=1500):
    a, b = pair.split("-")
    per = []
    for s in seeds:
        runs = runs_fn(s)
        ca, cb = curve(runs[a]), curve(runs[b])
        xs = sorted(set(ca) & set(cb))
        xs = [x for x in xs if x <= xmax]
        g = {x: ca[x] - cb[x] for x in xs}
        per.append(g)
        ax.plot(xs, [g[x] for x in xs], color=PAIR_COLOR[pair], lw=0.8, alpha=0.4, zorder=2)
    xs, ys = mean_on_common(per)
    ax.plot(xs, ys, color=PAIR_COLOR[pair], lw=2.2, zorder=3, label=f"mean of {len(per)} seeds")
    ax.plot([], [], color=PAIR_COLOR[pair], lw=0.8, alpha=0.4, label="one pretraining seed")
    RF.zero(ax)
    boundaries(ax, xmax)
    ax.set_title(f"{PAIR[pair]} pass@1", loc="left")
    ax.set_xlabel("RL step")
    ax.legend(loc="upper right")


# ── Paper C ───────────────────────────────────────────────────────────────────────────────────────────────────────

def fig_c_main():
    seeds = seeds_of(PC.main_set_runs, range(6))
    runs = {a: [PC.main_set_runs(s)[a] for s in seeds] for a in "ABC"}
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.4))
    arm_curves(axs[0], runs)
    boundaries(axs[0])
    axs[0].set_title("steps 0–1,500", loc="left")
    arm_curves(axs[1], runs, xmax=300)
    axs[1].set_title("zoom: steps 0–300", loc="left")
    for ax in axs:
        ax.set_xlabel("RL step")
        ax.set_ylabel("pass@1 (512 held-out problems, 8 samples, T = 1)")
    axs[0].legend(loc="lower right")
    save(fig, "c01_main_set_pass1", "P3.1 main task set: pass@1 over 1,500 RL steps, six pretraining seeds",
         f"Seeds {seeds}; A 3e-5, B 1e-5, C 3e-5 (each arm's R3 pick). Thin = one seed; thick = seed mean. "
         "Dashed = R1 boundaries.",
         "Every eval point (every 25 steps) of every run. Seeds 0–2: Phase 1.5 W3c; seeds 3–5: W6 (B, C) and P3.1 (A).",
         ["results/phase15/w3c/*/eval.jsonl", "results/phase15/w6/*/eval.jsonl", "results/phase16/c/*/eval.jsonl"])


def fig_c_main_gaps():
    seeds = seeds_of(PC.main_set_runs, range(6))
    fig, axs = plt.subplots(1, 3, figsize=(13, 4.0), sharey=True)
    for ax, pair in zip(axs, ("B-A", "C-A", "B-C")):
        gap_panel(ax, PC.main_set_runs, seeds, pair)
    axs[0].set_ylabel("difference in pass@1")
    save(fig, "c02_main_set_gaps", "P3.1 main task set: paired pass@1 gaps by step",
         "Gap within a pretraining seed (same θ₀ seed), every 25 steps. Thin = one seed; thick = mean over the six.",
         "The gap curves behind PAPERC.md's P3.1 table and the R1 lines.",
         ["results/phase15/w3c/*/eval.jsonl", "results/phase15/w6/*/eval.jsonl", "results/phase16/c/*/eval.jsonl"])


def fig_per_seed(name, title, runs_fn, seeds, sources, task_note=""):
    n = len(seeds)
    cols = 3
    rows = math.ceil(n / cols)
    fig, axs = plt.subplots(rows, cols, figsize=(12.5, 3.3 * rows + 0.4), sharex=True, sharey=True, squeeze=False)
    for i, s in enumerate(seeds):
        ax = axs[i // cols][i % cols]
        for arm, run in runs_fn(s).items():
            c = curve(run)
            xs = sorted(c)
            ax.plot(xs, [c[x] for x in xs], color=ARM[arm], lw=1.6, label=NAME[arm])
        boundaries(ax)
        ax.set_title(f"pretraining seed {s}", loc="left")
    for j in range(n, rows * cols):
        axs[j // cols][j % cols].axis("off")
    axs[0][0].legend(loc="lower right")
    for ax in axs[-1]:
        ax.set_xlabel("RL step")
    for r in axs:
        r[0].set_ylabel("pass@1")
    save(fig, name, title, "One panel per pretraining seed; each arm's own run." + task_note,
         "Per-seed curves, so a reviewer can see whether a mean gap comes from every seed or from one.", sources)


def fig_c_x1():
    seeds = seeds_of(PC.x1_runs, (0, 1, 2))
    runs = {a: [PC.x1_runs(s)[a] for s in seeds] for a in "ABC"}
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.4))
    arm_curves(axs[0], runs)
    boundaries(axs[0])
    axs[0].set_title("steps 0–1,500", loc="left")
    arm_curves(axs[1], runs, xmax=300)
    axs[1].set_title("zoom: steps 0–300 (Phase 1 X1 segment)", loc="left")
    for ax in axs:
        ax.set_xlabel("RL step")
        ax.set_ylabel("pass@1 on X1 (mul-5 + sort-10, 512 problems)")
    axs[0].legend(loc="lower right")
    save(fig, "c04_x1_pass1", "P3.2 harder set X1: pass@1 over 1,500 RL steps, three pretraining seeds",
         f"Seeds {seeds}; A 3e-5, B 1e-5, C 1e-5. Steps 0–300 are Phase 1's X1 runs; 300 → 1,500 resumed from their "
         "step-300 checkpoints (A39).",
         "Thin = one seed; thick = seed mean; dashed = R1 boundaries.", ["results/phase16/x1/*/eval.jsonl"])


def fig_c_x1_gaps():
    seeds = seeds_of(PC.x1_runs, (0, 1, 2))
    fig, axs = plt.subplots(1, 3, figsize=(13, 4.0), sharey=True)
    for ax, pair in zip(axs, ("B-A", "C-A", "B-C")):
        gap_panel(ax, PC.x1_runs, seeds, pair)
    axs[0].set_ylabel("difference in pass@1 (X1)")
    save(fig, "c05_x1_gaps", "P3.2 X1: paired pass@1 gaps by step",
         "Gap within a pretraining seed, every 25 steps. Thin = one seed; thick = mean over the three.",
         "The gap curves behind PAPERC.md's P3.2 table (the reading “unsaturated at the cap”).",
         ["results/phase16/x1/*/eval.jsonl"])


def fig_c_x1_tasks():
    seeds = seeds_of(PC.x1_runs, (0, 1, 2))
    runs = {a: [PC.x1_runs(s)[a] for s in seeds] for a in "ABC"}
    tasks = sorted({t for s in seeds for r in PC.x1_runs(s).values() for x in jl(Path(r) / "eval.jsonl")[:1]
                    for t in x.get("by_task", {})})
    fig, axs = plt.subplots(1, len(tasks), figsize=(5.6 * len(tasks), 4.2), squeeze=False)
    for ax, t in zip(axs[0], tasks):
        arm_curves(ax, runs, task=t)
        boundaries(ax)
        ax.set_title(f"task {t} (256 problems)", loc="left")
        ax.set_xlabel("RL step")
        ax.set_ylabel("pass@1")
    axs[0][0].legend(loc="lower right")
    save(fig, "c06_x1_by_task", "P3.2 X1 per task: pass@1 by step",
         "eval.jsonl by_task; thin = one seed, thick = seed mean.",
         "Whether the X1 gap comes from one task kind or both.", ["results/phase16/x1/*/eval.jsonl (by_task)"])


def fig_c_d():
    seeds = [s for s in range(6) if (PC.d_runs(s) / "eval.jsonl").exists()]
    runs = {"B": [PC.b_runs(s) for s in seeds], "D": [PC.d_runs(s) for s in seeds]}
    xmax = max(max(curve(r)) for r in runs["D"])
    fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.3))
    arm_curves(axs[0], runs, xmax=xmax)
    boundaries(axs[0], xmax)
    axs[0].set_title(f"pass@1, steps 0–{xmax}", loc="left")
    axs[0].set_xlabel("RL step")
    axs[0].set_ylabel("pass@1")
    axs[0].legend(loc="lower right")
    tost = json.loads((RES / "paperc/paperc.json").read_text())["p33"].get("tost_D_minus_B") or {}
    per = []
    for s in seeds:
        cd, cb = curve(PC.d_runs(s)), curve(PC.b_runs(s))
        xs = sorted(x for x in set(cd) & set(cb) if x <= xmax)
        g = {x: cd[x] - cb[x] for x in xs}
        per.append(g)
        axs[1].plot(xs, [g[x] for x in xs], color=ARM["D"], lw=0.8, alpha=0.45)
    xs, ys = mean_on_common(per)
    axs[1].plot(xs, ys, color=ARM["D"], lw=2.2, label=f"D − B, mean of {len(per)} seeds")
    if tost.get("margin"):
        for m in (-tost["margin"], tost["margin"]):
            axs[1].axhline(m, color=RF.INK2, lw=1, ls=(0, (4, 3)))
        axs[1].plot([], [], color=RF.INK2, lw=1, ls=(0, (4, 3)), label=f"R5 margin ±{tost['margin']}")
    if tost.get("ci90"):
        axs[1].errorbar([tost["step"]], [tost["mean"]], yerr=[[tost["mean"] - tost["ci90"][0]], [tost["ci90"][1] - tost["mean"]]],
                        fmt="o", color=RF.INK, capsize=4, label=f"TOST at {tost['step']}: 90% CI ({tost['outcome']})", zorder=5)
    RF.zero(axs[1])
    axs[1].set_title("D − B pass@1 by step", loc="left")
    axs[1].set_xlabel("RL step")
    axs[1].legend(loc="lower right")
    save(fig, "c07_d_vs_b", "P3.3 D (merge of C's snapshots) against B, six seeds",
         "D at 3e-5, run to 1,500 steps; R1 called D saturated at 600, where the TOST is read (the point). B is the main "
         "set's B (1e-5). Right: paired D − B.",
         "The data behind PAPERC.md's P3.3 lines.", ["results/phase16/d/*/eval.jsonl", "results/phase15/w3c|w6/*B*/eval.jsonl",
                                                      "results/phase16/paperc/paperc.json"])


def p34_rows():
    return json.loads((RES / "paperc/paperc.json").read_text())["p34"]["rows"]


def arm_of(run):
    return run.split("-n-s")[1].split("-")[1]


def fig_c_p34():
    rows = p34_rows()
    by = {}
    for r in rows:
        by.setdefault(r["run"], {})[r["step"]] = r
    metrics = [("dfwe_L512", "Δ val_fwe, L512 (nats)"), ("kl", "kl_exact"), ("norm", "‖Δθ‖"),
               ("pass1", "pass@1"), ("pass8", "pass@8"), ("pass64", "pass@64")]
    fig, axs = plt.subplots(2, 3, figsize=(12.5, 7.2))
    for ax, (k, lab) in zip(axs.flat, metrics):
        for run, st in sorted(by.items()):
            a = arm_of(run)
            xs = [s for s in (300, 1500) if s in st and st[s].get(k) is not None]
            ax.plot(xs, [st[s][k] for s in xs], color=ARM[a], lw=1.1, alpha=0.75, marker="o", ms=4)
        ax.set_xticks([300, 1500])
        ax.set_xlim(150, 1650)
        ax.set_title(lab, loc="left")
        ax.set_xlabel("RL step of the checkpoint")
    axs[0][0].legend(handles=[Line2D([], [], color=ARM[a], marker="o", label=NAME[a]) for a in "ABC"], loc="upper left")
    save(fig, "c08_p34_300_vs_1500", "P3.4 the same runs at step 300 and step 1,500",
         "One line per run (A, B, C × seeds 0–5; s2 C has no step-1,500 checkpoint). Same tools (p16_final_measure.py).",
         "Forgetting, move, KL to the base model and pass@k at both checkpoints of each run.",
         ["results/phase16/fm/p16-fm-p34-*/*/", "results/phase16/paperc/paperc.json"])


def fig_c_p34_move():
    rows = p34_rows()
    fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.4))
    for ax, (k, lab) in zip(axs, (("dfwe_L512", "Δ val_fwe, L512 (nats)"), ("kl", "kl_exact"))):
        for r in rows:
            a = arm_of(r["run"])
            if r.get(k) is None or r.get("norm") is None:
                continue
            ax.scatter([r["norm"]], [r[k]], s=34, color=ARM[a] if r["step"] == 1500 else "white",
                       edgecolor=ARM[a], lw=1.4, zorder=3)
        ax.set_xlabel("‖Δθ‖ (fp32, from θ₀)")
        ax.set_ylabel(lab)
        ax.set_title(f"{lab} against the move", loc="left")
    hs = [Line2D([], [], color=ARM[a], marker="o", ls="", label=NAME[a]) for a in "ABC"]
    hs += [Line2D([], [], color=RF.INK2, marker="o", ls="", mfc="white", label="step 300"),
           Line2D([], [], color=RF.INK2, marker="o", ls="", label="step 1,500")]
    axs[0].legend(handles=hs, loc="upper left")
    save(fig, "c09_p34_forgetting_vs_move", "P3.4 forgetting and KL against the size of the move",
         "Open = step-300 checkpoint, filled = step 1,500; colour = arm.",
         "Whether B's lower forgetting at 1,500 is a smaller move (B runs at 1e-5) or less forgetting per unit move.",
         ["results/phase16/paperc/paperc.json"])


def fig_c_dynamics():
    seeds = seeds_of(PC.main_set_runs, range(6))
    keys = [("entropy", "policy entropy (rollouts)"), ("kl", "KL(π‖π₀), k3 on rollouts"),
            ("update_norm", "‖θ_t − θ₀‖"), ("response_len", "response length (tokens)")]
    fig, axs = plt.subplots(2, 2, figsize=(12, 7))
    for ax, (k, lab) in zip(axs.flat, keys):
        for arm in "ABC":
            cs = [step_series(PC.main_set_runs(s)[arm], k) for s in seeds]
            cs = [c for c in cs if c]
            if not cs:
                continue
            xs, ys = mean_on_common(cs)
            ax.plot(xs, ys, color=ARM[arm], lw=1.1, label=f"{NAME[arm]} (mean of {len(cs)})")
        boundaries(ax)
        ax.set_title(lab, loc="left")
        ax.set_xlabel("RL step")
    axs[0][0].legend(loc="upper right")
    save(fig, "c10_main_set_dynamics", "P3.1 RL dynamics on the main set (every step, seed mean)",
         "steps.jsonl of the 18 runs; unsmoothed per-step means over the pretraining seeds.",
         "Entropy, KL, move and response length, for checking collapse or drift behind the pass@1 curves.",
         ["results/phase15/w3c|w6/*/steps.jsonl", "results/phase16/c/*/steps.jsonl"])


def fig_c_x1_prerl():
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
    for s in (0, 1, 2):
        for a, run in PC.x1_runs(s).items():
            p64 = PC.prerl_x1(s, a)
            c = curve(run)
            if p64 is None or not c:
                continue
            axs[0].scatter([p64], [c.get(300)], s=40, color="white", edgecolor=ARM[a], lw=1.4, zorder=3)
            axs[0].scatter([p64], [c.get(1500)], s=40, color=ARM[a], zorder=3)
            axs[1].scatter([p64], [c.get(1500, float("nan")) - c.get(0, float("nan"))], s=40, color=ARM[a], zorder=3)
    axs[0].set_xlabel("pre-RL pass@64 on X1 (64 samples, T = 1)")
    axs[0].set_ylabel("pass@1 after RL")
    axs[0].set_title("pass@1 at step 300 (open) and 1,500 (filled)", loc="left")
    axs[1].set_xlabel("pre-RL pass@64 on X1")
    axs[1].set_ylabel("pass@1 gain, step 0 → 1,500")
    axs[1].set_title("RL gain against headroom", loc="left")
    axs[0].legend(handles=[Line2D([], [], color=ARM[a], marker="o", ls="", label=NAME[a]) for a in "ABC"], loc="lower right")
    save(fig, "c11_x1_prerl_headroom", "P3.2 X1: pre-RL pass@64 (R2's input) against what RL reached",
         "Nine inits (A, B, C × seeds 0–2); pre-RL pass@64 measured on the Azure ML lane aml16-x1.",
         "Pre-RL headroom on X1 differs by arm (see the x axis); the X1 gap may mix headroom with plasticity.",
         ["results/phase16/x1prerl/p16-x1prerl/*/passk_after.json", "results/phase16/x1/*/eval.jsonl"])


# ── Part 1 additions (P1.2) ───────────────────────────────────────────────────────────────────────────────────────

def offpolicy():
    return json.loads((RES / "offpolicy/offpolicy.json").read_text())


def fig_a_rise():
    o = offpolicy()
    pairs = o["rise_pairs"] + o.get("p12b_k16", {}).get("rise_pairs", [])
    fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.3))
    for s in (0, 1, 2):
        ps = sorted([p for p in pairs if p["seed"] == s], key=lambda p: p["k"])
        ks = [p["k"] for p in ps]
        for arm, key in (("A", "rise_A"), ("B", "rise_B")):
            axs[0].plot(ks, [p[key] for p in ps], color=ARM[arm], lw=1.3, marker="o", ms=4, alpha=0.85)
        axs[1].plot(ks, [p["B_minus_A"] for p in ps], color=RF.RAMP6[1 + 2 * s], lw=1.6, marker="o", ms=5,
                    label=f"seed {s}")
    for ax in axs:
        ax.set_xscale("log", base=2)
        ax.set_xticks([2, 4, 8, 16])
        ax.set_xticklabels(["2", "4", "8", "16"])
        ax.set_xlabel("updates per batch k")
    axs[0].set_ylabel("rise = Δ val_fwe(k) − Δ val_fwe(k = 1)")
    axs[0].set_title("rise with k per arm (one line per seed)", loc="left")
    axs[0].legend(handles=[Line2D([], [], color=ARM[a], marker="o", label=NAME[a]) for a in "AB"], loc="upper left")
    RF.zero(axs[1])
    axs[1].set_ylabel("rise B − rise A")
    axs[1].set_title("B's rise minus A's (the sign test's pairs)", loc="left")
    axs[1].legend(loc="upper left")
    save(fig, "a07_p12_rise_with_k", "P1.2 off-policy dose: does B's forgetting rise faster with k than A's?",
         "k = 2, 4, 8 (pre-registered, 9 pairs) and k = 16 (P1.2b, A42). Δ val_fwe on L512, nats.",
         "The pairs of OFFPOLICY.md's sign tests.", ["results/phase16/offpolicy/offpolicy.json"])


def fig_a_k_measures():
    o = offpolicy()
    rows = [r for r in o["table"] if not r["negzero"]]
    fig, axs = plt.subplots(1, 3, figsize=(13, 4.1))
    for ax, (key, lab) in zip(axs, (("dfwe", "Δ val_fwe L512 (nats)"), ("norm", "‖Δθ‖"), ("kl", "kl_exact"))):
        for arm in "AB":
            for s in (0, 1, 2):
                rr = sorted([r for r in rows if r["arm"] == arm and r["seed"] == s and r.get(key) is not None], key=lambda r: r["k"])
                ax.plot([r["k"] for r in rr], [r[key] for r in rr], color=ARM[arm], lw=1.2, marker="o", ms=4, alpha=0.8)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xticks([1, 2, 4, 8, 16])
        ax.set_xticklabels(["1", "2", "4", "8", "16"])
        ax.set_xlabel("updates per batch k")
        ax.set_title(lab, loc="left")
    axs[0].legend(handles=[Line2D([], [], color=ARM[a], marker="o", label=NAME[a] + " (3 seeds)") for a in "AB"],
                  loc="upper left")
    save(fig, "a08_p12_measures_vs_k", "P1.2 forgetting, move and KL against k (log–log), A and B at RL LR 3e-5",
         "k = 1 from W1, k = 4 from W5/P1.3, k = 2, 8, 16 from P1.2/P1.2b; one line per arm and seed.",
         "OFFPOLICY.md's main table as curves.", ["results/phase16/offpolicy/offpolicy.json"])


def fig_a_k_dynamics():
    kdir = RES / "k"
    fig, axs = plt.subplots(2, 2, figsize=(12, 7))
    ks = [(2, RF.RAMP6[0]), (8, RF.RAMP6[3]), (16, RF.RAMP6[5])]
    for col, arm in enumerate("AB"):
        for k, colr in ks:
            runs = [kdir / f"rl-p16-k-n-s{s}-{arm}-lr3e-5-k{k}" for s in (0, 1, 2)]
            runs = [r for r in runs if (r / "eval.jsonl").exists()]
            for row, (fn, lab) in enumerate(((lambda r: curve(r), "pass@1"), (lambda r: step_series(r, "entropy"), "entropy"))):
                cs = [fn(r) for r in runs]
                cs = [c for c in cs if c]
                if not cs:
                    continue
                xs, ys = mean_on_common(cs)
                axs[row][col].plot(xs, ys, color=colr, lw=1.4, label=f"k = {k} (mean of {len(cs)})")
                axs[row][col].set_title(f"{NAME[arm]}: {lab}", loc="left")
                axs[row][col].set_xlabel("RL batch (step)")
    axs[0][0].legend(loc="lower right")
    save(fig, "a09_p12_dynamics_by_k", "P1.2 pass@1 and entropy during the k-runs",
         "Seed means (3 seeds) of the P1.2/P1.2b runs at k = 2, 8, 16; entropy per step, unsmoothed.",
         "R11's inputs (entropy 251–300 and pass@1 at 300) in context.", ["results/phase16/k/*/eval.jsonl", "results/phase16/k/*/steps.jsonl"])


def main():
    for f in (fig_c_main, fig_c_main_gaps,
              lambda: fig_per_seed("c03_main_set_per_seed", "P3.1 main task set: every seed's A, B, C curves",
                                   PC.main_set_runs, seeds_of(PC.main_set_runs, range(6)),
                                   ["results/phase15/w3c|w6/*/eval.jsonl", "results/phase16/c/*/eval.jsonl"]),
              fig_c_x1, fig_c_x1_gaps, fig_c_x1_tasks,
              lambda: fig_per_seed("c12_x1_per_seed", "P3.2 X1: every seed's A, B, C curves", PC.x1_runs,
                                   seeds_of(PC.x1_runs, (0, 1, 2)), ["results/phase16/x1/*/eval.jsonl"]),
              fig_c_d, fig_c_p34, fig_c_p34_move, fig_c_dynamics, fig_c_x1_prerl,
              fig_a_rise, fig_a_k_measures, fig_a_k_dynamics):
        f()
    INDEX.sort(key=lambda x: x["file"])
    (OUT / "index.json").write_text(json.dumps(INDEX, indent=1, ensure_ascii=False) + "\n")
    print(f"{len(INDEX)} figures -> {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
