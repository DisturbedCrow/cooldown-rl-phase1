"""Stage 4 tables the review dossier needs that analysis/stage4_wave2.py does not make, plus one figure.

    HF_HUB_OFFLINE=1 python analysis/stage4_review.py   # -> results/stage4/review_tables.json, analysis/fig/stage4_dynamics.*

All from the committed run logs (results/stage4/<lane>/<run>/{segment,eval,steps,rollouts}.jsonl), counted runs only
(the same discovery and counting rule as stage4_wave2.load_runs):
- every counted RL run, one row each (pass@1, pass@8, greedy at steps 0 and 300, per-task pass@1, GPU, skipped);
- H4 (spec §7): length, max-length rate and repetition at step 0 vs step 300 of the eval (512 problems x 8 samples), and
  repetition after the answer marker (EXTENSIONS_PREREG.md addition 4) computed post hoc from rollouts.jsonl (4 logged
  completions per step) for every run, steps 1-25 vs 276-300, with the run's own marker and the SmolLM2 tokenizer;
- training dynamics (spec §8 Stage 4): entropy, KL, update norm, correctness, mixed-group fractions, step time;
- per arm @ LR: means over seeds of all of the above.
Nothing here tests a hypothesis beyond the pre-registered H4 reading; the dynamics are descriptive.
"""
import json
from pathlib import Path
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import stage4_wave2 as W  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
MARKER = {"n": "####", "s": "Final answer:"}
FIRST, LAST = (1, 25), (276, 300)


def mean(xs):
    xs = [x for x in xs if x is not None]
    return statistics.fmean(xs) if xs else None


def window(rows, key, lo, hi):
    return mean([r.get(key) for r in rows if lo <= r.get("step", -1) <= hi])


def tokenizer():
    from train.load import load_tokenizer
    return load_tokenizer()


def rep_after_marker(rollouts, lo, hi, marker, encode):
    from rl import metrics as M
    texts = [r["completion"] for r in rollouts if lo <= r.get("step", -1) <= hi and "completion" in r]
    return (M.repetition_after_marker(texts, encode, marker), len(texts)) if texts else (None, 0)


def run_row(row, folder_path, tok):
    d = folder_path
    ev = W.jl(d / "eval.jsonl")
    st = W.jl(d / "steps.jsonl")
    ro = W.jl(d / "rollouts.jsonl")
    e0 = next((e for e in ev if e["step"] == 0), {})
    e1 = next((e for e in reversed(ev) if e["step"] == 300), {})
    enc = (lambda s: list(tok(s, add_special_tokens=False)["input_ids"])) if tok else None
    marker = MARKER[row["track"]]
    r_first, n_first = rep_after_marker(ro, *FIRST, marker, enc) if enc else (None, 0)
    r_last, n_last = rep_after_marker(ro, *LAST, marker, enc) if enc else (None, 0)
    out = dict(row)
    out.update({
        "set": "X1" if row["ext"] == "x1" else "KL 1e-3" if row["ext"] == "kl" else ("Track S" if row["track"] == "s" else "main"),
        "pass8_pre": e0.get("pass8"), "pass8_final": e1.get("pass8"),
        "by_task_pre": {k: v.get("pass1") for k, v in e0.get("by_task", {}).items()},
        "by_task_final": {k: v.get("pass1") for k, v in e1.get("by_task", {}).items()},
        "late": [next((e["pass1"] for e in ev if e["step"] == k), None) for k in (200, 250, 300)],
        "eval_len": [e0.get("sampled_response_len"), e1.get("sampled_response_len")],
        "eval_maxlen": [e0.get("sampled_max_len_frac"), e1.get("sampled_max_len_frac")],
        "eval_rep": [e0.get("sampled_repetition_rate"), e1.get("sampled_repetition_rate")],
        "greedy_maxlen": [e0.get("greedy_max_len_frac"), e1.get("greedy_max_len_frac")],
        "rep_after_marker_posthoc": [r_first, r_last], "rep_after_marker_n": [n_first, n_last],
        "rep_after_marker_logged": [window(st, "repetition_after_marker", *FIRST), window(st, "repetition_after_marker", *LAST)],
        "entropy": [window(st, "entropy", 1, 10), window(st, "entropy", 141, 160), window(st, "entropy", 291, 300)],
        "kl_last10": window(st, "kl", 291, 300),
        "update_norm_300": next((r.get("update_norm") for r in reversed(st) if r.get("step") == 300), None),
        "correct_frac": [window(st, "correct_frac", 1, 10), window(st, "correct_frac", 291, 300)],
        "mixed_mean": mean([1 - r["zero_adv_group_frac"] for r in st if r.get("zero_adv_group_frac") is not None]),
        "correct_mixed_mean": mean([r.get("correct_mixed_group_frac") for r in st]),
        "train_len": [window(st, "response_len", 1, 10), window(st, "response_len", 291, 300)],
        "train_maxlen": [window(st, "max_len_frac", 1, 10), window(st, "max_len_frac", 291, 300)],
        "s_per_step": statistics.median([r["step_s"] for r in st if r.get("step_s")]) if st else None,
        "steps_logged": len({r.get("step") for r in st}),
    })
    return out


def group(rows):
    """Means over seeds per (set, track, arm, lr)."""
    groups = {}
    for r in rows:
        groups.setdefault((r["set"], r["arm"], r["lr"]), []).append(r)
    out = []
    for (s, arm, lr), rs in sorted(groups.items(), key=lambda kv: (kv[0][0], W.ARMS.index(kv[0][1]) if kv[0][1] in W.ARMS else 99, -kv[0][2])):
        def m(f, i=None):
            return mean([(r[f][i] if i is not None else r[f]) if r[f] is not None else None for r in rs])
        tasks = sorted({k for r in rs for k in r["by_task_final"]})
        out.append({"set": s, "arm": arm, "lr": lr, "n": len(rs), "seeds": sorted(r["seed"] for r in rs if r["seed"] is not None),
                    "pre": m("pre"), "final": m("final"), "pass8_pre": m("pass8_pre"), "pass8_final": m("pass8_final"),
                    "greedy_pre": m("pre_greedy"), "greedy_final": m("final_greedy"),
                    "late": [m("late", 0), m("late", 1), m("late", 2)],
                    "by_task_final": {k: mean([r["by_task_final"].get(k) for r in rs]) for k in tasks},
                    "by_task_pre": {k: mean([r["by_task_pre"].get(k) for r in rs]) for k in tasks},
                    "eval_len": [m("eval_len", 0), m("eval_len", 1)], "eval_maxlen": [m("eval_maxlen", 0), m("eval_maxlen", 1)],
                    "eval_rep": [m("eval_rep", 0), m("eval_rep", 1)],
                    "rep_after_marker_posthoc": [m("rep_after_marker_posthoc", 0), m("rep_after_marker_posthoc", 1)],
                    "entropy": [m("entropy", 0), m("entropy", 1), m("entropy", 2)], "kl_last10": m("kl_last10"),
                    "update_norm_300": m("update_norm_300"), "correct_frac": [m("correct_frac", 0), m("correct_frac", 1)],
                    "mixed_mean": m("mixed_mean"), "correct_mixed_mean": m("correct_mixed_mean"),
                    "train_len": [m("train_len", 0), m("train_len", 1)], "train_maxlen": [m("train_maxlen", 0), m("train_maxlen", 1)],
                    "s_per_step": m("s_per_step"), "gpus": sorted({r["gpu"] for r in rs})})
    return out


def dynamics_figure(rows):
    import figures as base
    from figures import INK2
    from fig_stage2 import Axes, legend, notes, t
    from fig_stage3 import ARM_COLOR
    series = [("A", 3e-5, "A no cooldown @ 3e-5"), ("B", 1e-5, "B linear cooldown @ 1e-5"), ("C", 3e-5, "C constant LR @ 3e-5"),
              ("D", 3e-5, "D merge of C @ 3e-5")]
    panels = [("correct_frac", "fraction of rollouts correct", (0, 1)), ("entropy", "token entropy of rollouts", None),
              ("kl", "KL(π_t ‖ π_0)", None), ("response_len", "response length (tokens)", None),
              ("max_len_frac", "fraction hitting 256 tokens", None), ("mixed", "mixed-group fraction", (0, 1))]
    curves = {}
    for arm, lr, _ in series:
        runs = [r for r in rows if r["set"] == "main" and r["arm"] == arm and r["lr"] == lr]
        per_step = {}
        for r in runs:
            for x in W.jl(Path(r["path"]) / "steps.jsonl"):
                v = dict(x)
                if x.get("zero_adv_group_frac") is not None:
                    v["mixed"] = 1 - x["zero_adv_group_frac"]
                per_step.setdefault(x["step"], []).append(v)
        curves[arm] = per_step
    W_, H_ = 1100, 760
    body = []
    for i, (key, label, ylim) in enumerate(panels):
        col, rowi = i % 3, i // 3
        left, top = 80 + col * 340, 150 + rowi * 280
        pts = {}
        for arm, _, _ in series:
            steps = sorted(curves[arm])
            raw = [(s, mean([v.get(key) for v in curves[arm][s]])) for s in steps]
            sm = []
            for j in range(len(raw)):
                win = [y for _, y in raw[max(0, j - 9):j + 1] if y is not None]
                sm.append((raw[j][0], statistics.fmean(win) if win else None))
            pts[arm] = sm
        ys = [y for p in pts.values() for _, y in p if y is not None]
        lo, hi = ylim or (0, max(ys) * 1.08 if ys else 1)
        ax = Axes(f"dyn{i}", (left, top, left + 270, top + 190), (0, 300), (lo, hi))
        ticks = [lo + k * (hi - lo) / 4 for k in range(5)]
        fmt = (lambda v: f"{v:.2f}") if hi <= 2 else (lambda v: f"{v:.0f}")
        if hi < 0.2:
            fmt = lambda v: f"{v:.3f}"  # noqa: E731
        ax.yaxis(ticks, fmt, label)
        ax.xaxis([0, 100, 200, 300], lambda v: f"{v:.0f}", "GRPO step")
        for arm, _, _ in series:
            ax.line(pts[arm], ARM_COLOR[arm])
        body += ax.body
    leg, _ = legend(24, 96, [(name, ARM_COLOR[arm], None) for arm, _, name in series], max_x=1080)
    cap, _ = notes(["Track N, frozen tasks (mul 3 + sort 8), the H2 comparison set at its LRs. Each line is the mean over seeds 0-2"
                    " of the per-step training log (64 prompts x 8 rollouts), smoothed over the last 10 steps. Descriptive"
                    " only (not a pre-registered test). Source: results/stage4/*/rl-n-s*/steps.jsonl via analysis/stage4_review.py."],
                   24, 730, width=190)
    return base.svg(W_, H_, leg + body + cap, "Stage 4: training dynamics during GRPO",
                    "correctness, entropy, KL, length, max-length rate, mixed groups")


def eval_curves(rows, sets, arm, lr, track=None):
    """Mean over seeds of eval pass@1 (T = 1) against RL step, for one set / arm / LR."""
    runs = [r for r in rows if r["set"] in sets and r["arm"] == arm and r["lr"] == lr]
    by_step = {}
    for r in runs:
        for e in W.jl(Path(r["path"]) / "eval.jsonl"):
            if e.get("pass1") is not None:
                by_step.setdefault(e["step"], []).append(e["pass1"])
    return [(s, statistics.fmean(v)) for s, v in sorted(by_step.items())], len(runs)


def curves_figures(rows):
    import figures as base
    from figures import INK2, S1, S2, S3, S4
    from fig_stage2 import Axes, legend, notes
    color = {"A": S1, "B": S2, "C": S3, "D": S4, "Cx": S3, "Dx": S4}
    out = {}

    def panel(body, name, box, title, lines, ylo=0.0):
        ax = Axes(name, box, (0, 300), (ylo, 1.0))
        ax.yaxis([ylo + k * (1 - ylo) / 4 for k in range(5)], lambda v: f"{v:.2f}", title)
        ax.xaxis([0, 100, 200, 300], lambda v: f"{v:.0f}", "GRPO step")
        for pts, col, width in lines:
            ax.line(pts, col, width)
            for x, y in pts:
                ax.dot(x, y, col, r=3)
        body += ax.body

    # 1. the H2 comparison set at both RL LRs
    body = []
    for c, lr in enumerate((3e-5, 1e-5)):
        lines = [(eval_curves(rows, ("main",), a, lr)[0], color[a], 2.5) for a in ("A", "C", "D", "B")]
        panel(body, f"h2c{c}", (90 + c * 520, 150, 90 + c * 520 + 440, 470), f"pass@1 (T = 1), RL LR {lr:.0e}", lines)
    leg, _ = legend(24, 100, [("A no cooldown", S1, None), ("C constant LR", S3, None), ("D merge of C", S4, None),
                              ("B linear cooldown", S2, None)], max_x=1080)
    cap, _ = notes(["Track N, frozen tasks (mul 3 + sort 8): eval pass@1 at T = 1 on the 512 held-out problems (8 samples each), every 25 steps, "
                    "mean over seeds 0-2. A's pick is 3e-5 and B's 1e-5 (pre-registered rule); every arm ran at both. "
                    "Source: results/stage4/*/rl-n-s*/eval.jsonl via analysis/stage4_review.py."], 24, 520, width=185)
    out["stage4_eval_curves"] = base.svg(1100, 580, leg + body + cap, "Stage 4: RL learning curves of A, C, D and B",
                                        "the cooled-down arms start higher and stay higher; A and C are still climbing at step 300")

    # 2. dose: C (0%) ... B (100%) as a single-hue ramp
    ramp = [("C", "C 0%", "#a9c8f2"), ("E05", "E05 5%", "#7fadea"), ("E10", "E10 10%", "#5591e0"), ("E25", "E25 25%", "#2f75cf"),
            ("E50", "E50 50%", "#1d58a6"), ("B", "B 100%", "#0f3a72")]
    body = []
    for c, lr in enumerate((3e-5, 1e-5)):
        lines = [(eval_curves(rows, ("main",), a, lr)[0], col, 2.2) for a, _, col in ramp]
        panel(body, f"dose{c}", (90 + c * 520, 150, 90 + c * 520 + 440, 470), f"pass@1 (T = 1), RL LR {lr:.0e}", lines, ylo=0.2)
    leg, _ = legend(24, 100, [(f"{lab} of the branch decaying", col, None) for _, lab, col in ramp], max_x=1080)
    cap, _ = notes(["Track N, frozen tasks: the cooldown-length arms (E) between C (no decay) and B (decay over the whole branch); darker = "
                    "longer cooldown. Mean over seeds 0-2 of eval pass@1 at T = 1. Source: analysis/stage4_review.py."], 24, 520, width=185)
    out["stage4_dose_curves"] = base.svg(1100, 580, leg + body + cap, "Stage 4: RL learning curves by cooldown length (H6)",
                                        "longer cooldown starts higher and ends higher")

    # 3. X1 and Track S
    body = []
    x1 = [(eval_curves(rows, ("X1",), "A", 3e-5)[0], S1, 2.5), (eval_curves(rows, ("X1",), "C", 1e-5)[0], S3, 2.5),
          (eval_curves(rows, ("X1",), "B", 1e-5)[0], S2, 2.5)]
    panel(body, "x1", (90, 150, 400, 470), "X1 (mul 5 + sort 10): pass@1", x1)
    for c, lr in enumerate((3e-5, 1e-5)):
        lines = [(eval_curves(rows, ("Track S",), a, lr)[0], color[a], 2.5) for a in ("A", "Cx", "Dx", "B")]
        panel(body, f"ts{c}", (470 + c * 330, 150, 470 + c * 330 + 260, 470), f"Track S, RL LR {lr:.0e}: pass@1", lines)
    leg, _ = legend(24, 100, [("A / A_S no cooldown", S1, None), ("C (X1) / Cx (Track S, exploratory)", S3, None),
                              ("Dx (Track S, exploratory)", S4, None), ("B / B_S linear cooldown", S2, None)], max_x=1080)
    cap, _ = notes(["Left: extension X1, matched headroom, Track N, mean over seeds 0-2 (A at 3e-5, B and C at 1e-5). Right: Track S "
                    "(SmolLM2-135M, one seed) on add 3 + sub 2 + sort 7; Cx and Dx are exploratory stand-ins for the unstable C_S. "
                    "Source: analysis/stage4_review.py."], 24, 520, width=185)
    out["stage4_x1_tracks_curves"] = base.svg(1100, 580, leg + body + cap, "Stage 4: RL learning curves on X1 and Track S",
                                             "with headroom (X1) B still ends highest; on Track S everything but A_S starts at the ceiling")
    return out


def main():
    results = ROOT / "results"
    runs, dups, not_counted = W.load_runs(results)
    try:
        tok = tokenizer()
    except Exception as why:  # noqa: BLE001
        print(f"no tokenizer ({why}); repetition after the marker is skipped")
        tok = None
    rows = []
    for key, row in sorted(runs.items(), key=lambda kv: kv[1]["run"]):
        path = results / "stage4" / row["folder"] / row["run"]
        r = run_row(row, path, tok)
        r["path"] = str(path)
        rows.append(r)
    grouped = group(rows)
    out = {"note": __doc__.strip().splitlines()[0], "counted_runs": len(rows), "duplicates": dups, "not_counted": not_counted,
           "windows": {"first": FIRST, "last": LAST}, "runs": [{k: v for k, v in r.items() if k != "path"} for r in rows],
           "by_arm": grouped}
    p = results / "stage4/review_tables.json"
    p.write_text(json.dumps(out, indent=1) + "\n")
    print(p, len(rows), "runs")
    from fig_stage2 import write_figure
    import figures as base
    for path in write_figure(dynamics_figure(rows), Path(base.FIG) / "stage4_dynamics"):
        print(path)
    for name, doc in curves_figures(rows).items():
        for path in write_figure(doc, Path(base.FIG) / name):
            print(path)


if __name__ == "__main__":
    main()
