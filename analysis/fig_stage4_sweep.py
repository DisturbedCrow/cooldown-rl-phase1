"""Stage 4 wave-1 figures (round-2 prompt §8): sweep curves per arm, paired A vs B at the picks, mixed groups.

Reads results/stage4/sweep/<run>/{eval.jsonl, steps.jsonl, segment.json} (small files copied from the sweep kernels'
outputs) and results/stage4/rl_lr_pick.json (analysis/rl_lr_pick.py). Called from analysis/figures.py.
"""
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figures as base  # noqa: E402
from figures import INK, INK2, S3, S4, S5  # noqa: E402
from fig_stage2 import SEEDS, Axes, Missing, legend, notes, t, write_figure  # noqa: E402
from fig_stage3 import ARM_COLOR  # noqa: E402

LRS = (3e-6, 1e-5, 3e-5)
LR_COLOR = {3e-6: S3, 1e-5: S4, 3e-5: S5}
LR_NAME = {3e-6: "3e-6", 1e-5: "1e-5", 3e-5: "3e-5"}


def jl(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()] if Path(path).exists() else []


def run_dir(results, seed, arm, lr):
    return results / "stage4" / "sweep" / f"rl-n-s{seed}-{arm}-lr{LR_NAME[lr]}"


def load_pick(results):
    p = results / "stage4" / "rl_lr_pick.json"
    if not p.exists():
        raise Missing("no rl_lr_pick.json")
    return json.loads(p.read_text())


def sweep_figure(results, arm):
    pick = load_pick(results)["by_arm"].get(arm, {}).get("pick")
    W, H = 1100, 900
    body = []
    metrics = (("pass1", "pass@1 (T = 1)"), ("pass8", "pass@8"), ("pass1_greedy", "greedy pass@1"))
    any_data = False
    for r, (key, label) in enumerate(metrics):
        for c, s in enumerate(SEEDS):
            left, top = 90 + c * 340, 130 + r * 240
            ax = Axes(f"sw{arm}{r}{c}", (left, top, left + 290, top + 170), (0, 300), (0, 1))
            ax.yaxis([0, 0.25, 0.5, 0.75, 1.0], lambda v: f"{v:.2f}", f"{label}, seed {s}" if c == 0 or r == 0 else None)
            ax.xaxis([0, 100, 200, 300], lambda v: f"{v:.0f}", "GRPO step" if r == 2 else None)
            for lr in LRS:
                ev = jl(run_dir(results, s, arm, lr) / "eval.jsonl")
                if not ev:
                    continue
                any_data = True
                ax.line([(e["step"], e[key]) for e in ev], LR_COLOR[lr], width=3 if lr == pick else 2,
                        dash=None if lr == pick else "5,4")
                last = ev[-1]
                ax.dot(last["step"], last[key], LR_COLOR[lr], r=4)
            body += ax.body
    if not any_data:
        raise Missing(f"no sweep runs for {arm}")
    items = [(f"RL LR {LR_NAME[lr]}" + (" (pick)" if lr == pick else ""), LR_COLOR[lr], None if lr == pick else "5,4")
             for lr in LRS]
    leg, _ = legend(24, 84, items)
    cap, _ = notes([f"Held-out eval every 25 steps (512 problems; pass@1 and pass@8 from 8 samples at T = 1, greedy = "
                    f"one sample at T = 0). Solid thick line = the pre-registered pick for {arm} (RL_LR_PREREG.md: "
                    "best mean over seeds of pass@1 at step 300 among LRs with all three seeds counted)."],
                   24, 860, width=170)
    return base.svg(W, H, leg + body + cap, f"Stage 4 RL-LR sweep, arm {arm}",
                    f"pick: {LR_NAME.get(pick, pick) if pick else 'none eligible'}")


def paired_figure(results):
    pk = load_pick(results)
    picks = {a: pk["by_arm"].get(a, {}).get("pick") for a in ("A", "B")}
    if not all(picks.values()):
        raise Missing("no pick for A or B")
    rows = {(r["arm"], r["seed"], r["lr"]): r for r in pk["runs"]}
    W, H = 1000, 660
    body = []
    lines = []
    for c, s in enumerate(SEEDS):
        left = 90 + c * 300
        ax = Axes(f"pair{s}", (left, 140, left + 240, 440), (-0.3, 1.3), (0, 1))
        ax.yaxis([0, 0.25, 0.5, 0.75, 1.0], lambda v: f"{v:.2f}", f"pass@1 (T = 1), seed {s}")
        ax.xaxis([0, 1], lambda v: "step 0" if v == 0 else "step 300")
        for arm in ("A", "B"):
            r = rows.get((arm, s, picks[arm]))
            if not r or r.get("pass1_300") is None:
                continue
            ax.line([(0, r["pass1_0"]), (1, r["pass1_300"])], ARM_COLOR[arm])
            for x, y in ((0, r["pass1_0"]), (1, r["pass1_300"])):
                ax.dot(x, y, ARM_COLOR[arm], r=5)
            ax.body.append(t(ax.X(1) + 8, ax.Y(r["pass1_300"]) + 4, f"Δ {r['delta_pass1']:+.3f}", 11, INK))
            hn = r.get("headroom_norm_gain")
            lines.append(f"seed {s} {arm} (LR {LR_NAME[picks[arm]]}): {r['pass1_0']:.3f} → {r['pass1_300']:.3f}, "
                         f"Δ {r['delta_pass1']:+.3f}, headroom-normalised {hn:+.3f}" if hn is not None else "")
        body += ax.body
    leg, _ = legend(24, 84, [("A no cooldown", ARM_COLOR["A"], None), ("B cooldown", ARM_COLOR["B"], None)])
    cap, _ = notes([*filter(None, lines), "Headroom-normalised gain (p300 − p0)/(1 − p0) is not pre-registered in the "
                    "spec (EXTENSIONS_PREREG.md addition 2)."], 24, 490, width=160)
    return base.svg(W, H, leg + body + cap, "Stage 4: A vs B at their picked RL LRs, paired by seed",
                    f"picks: A {LR_NAME[picks['A']]}, B {LR_NAME[picks['B']]}")


def mixed_figure(results):
    pk = load_pick(results)
    picks = {a: pk["by_arm"].get(a, {}).get("pick") for a in ("A", "B")}
    if not all(picks.values()):
        raise Missing("no pick for A or B")
    W, H = 1000, 520
    body = []
    for c, s in enumerate(SEEDS):
        left = 90 + c * 300
        ax = Axes(f"mix{s}", (left, 140, left + 250, 400), (0, 300), (0, 1))
        ax.yaxis([0, 0.25, 0.5, 0.75, 1.0], lambda v: f"{v:.2f}", f"mixed-group fraction, seed {s}")
        ax.xaxis([0, 100, 200, 300], lambda v: f"{v:.0f}", "GRPO step")
        for arm in ("A", "B"):
            st = jl(run_dir(results, s, arm, picks[arm]) / "steps.jsonl")
            ax.line([(x["step"], 1 - x["zero_adv_group_frac"]) for x in st if x.get("zero_adv_group_frac") is not None],
                    ARM_COLOR[arm])
        body += ax.body
    leg, _ = legend(24, 84, [("A no cooldown", ARM_COLOR["A"], None), ("B cooldown", ARM_COLOR["B"], None)])
    cap, _ = notes(["Per step: the fraction of the 64 prompts whose 8 rewards are not all equal (= 1 − zero_adv_group_frac),"
                    " i.e. the prompts that carry any gradient under the group-mean baseline. Prediction under the ceiling"
                    " explanation (EXTENSIONS_PREREG.md): B's is much lower from step 0."], 24, 450, width=160)
    return base.svg(W, H, leg + body + cap, "Stage 4: how many prompts carry a learning signal",
                    f"at the picks (A {LR_NAME[picks['A']]}, B {LR_NAME[picks['B']]})")


def figures_to_make(results):
    return [("stage4_sweep_A", lambda: sweep_figure(results, "A")), ("stage4_sweep_B", lambda: sweep_figure(results, "B")),
            ("stage4_ab_paired", lambda: paired_figure(results)), ("stage4_mixed_groups", lambda: mixed_figure(results))]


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
