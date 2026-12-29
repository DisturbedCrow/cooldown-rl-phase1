"""Assemble docs/REVIEW.md, the Phase 1 review dossier, from the hand-written parts in docs/review/, the stage write-ups
(analysis/STAGE*.md, included unchanged except heading levels and absolute links), tables generated from the committed
results, and docs/NUMBERS.md.

    HF_HUB_OFFLINE=1 .venv/bin/python analysis/stage4_review.py   # results/stage4/review_tables.json + figure
    .venv/bin/python tools/build_review.py                         # docs/REVIEW.md

Headings: the dossier uses levels 1-3 only (Notion has three). An included file's H1 is replaced by the dossier's own
section heading, its H2 becomes H3, and deeper headings become bold lines. Relative links and images become absolute
GitHub URLs, so the file reads the same on GitHub, in Notion, or anywhere else.
"""
import json
from pathlib import Path
import re
import statistics
import time

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
REPO = "https://github.com/DisturbedCrow/cooldown-rl-phase1"
BLOB = f"{REPO}/blob/master/"
TREE = f"{REPO}/tree/master/"
RAW = "https://raw.githubusercontent.com/DisturbedCrow/cooldown-rl-phase1/master/"
ARMS = ("A", "C", "E05", "E10", "E25", "E50", "D", "F", "Bp", "B")
ARM_NAME = {"Bp": "B′"}


def f(x, nd=3, sign=False):
    if x is None:
        return "—"
    return f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"


def arrow(a, b, nd=3):
    return f"{f(a, nd)} → {f(b, nd)}"


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def absolutize(text, base):
    """Relative markdown links/images (relative to the file's folder `base`, repo-relative) -> absolute URLs."""
    def fix(m):
        bang, label, target = m.group(1), m.group(2), m.group(3)
        if re.match(r"^(https?:|mailto:|#)", target):
            return m.group(0)
        path = (Path(base) / target).as_posix()
        parts = []
        for p in path.split("/"):
            if p == "..":
                parts and parts.pop()
            elif p not in (".", ""):
                parts.append(p)
        rel = "/".join(parts)
        if bang:
            return f"![{label}]({RAW}{rel})"
        return f"[{label}]({(TREE if rel.endswith('/') or '.' not in rel.split('/')[-1] else BLOB)}{rel})"
    return re.sub(r"(!?)\[([^\]]*)\]\(([^)\s]+)\)", fix, text)


def include(path, title, drop_h1=True):
    """A stage file under a dossier H2 `title`: its H1 dropped, H2 -> H3, deeper -> bold. Code fences untouched."""
    src = (ROOT / path).read_text()
    base = str(Path(path).parent)
    out, fence = [f"## {title}", "", f"*Included from [{path}]({BLOB}{path}).*", ""], False
    for line in src.splitlines():
        if line.strip().startswith("```"):
            fence = not fence
            out.append(line)
            continue
        m = None if fence else re.match(r"^(#{1,6})\s+(.*)$", line)
        if m:
            level, text = len(m.group(1)), m.group(2)
            if level == 1:
                if drop_h1:
                    continue
                out.append(f"### {text}")
            elif level == 2:
                out.append(f"### {text}")
                if text.startswith("Pre-RL measurements (three seeds, partial)"):
                    out += ["", "*Note added in the dossier: this subsection is the launch pods' partial measurement, kept for its ECE"
                            " values and the history. The complete measurements of all 30 models are the last subsection of § 5b and"
                            " § 6D.*"]
            else:
                out.append(f"**{text}**")
            continue
        out.append(line)
    return absolutize("\n".join(out), base)


def part(name):
    return (ROOT / "docs/review" / name).read_text().replace("{{BUILT}}", time.strftime("%Y-%m-%d %H:%M IST"))


# ---------------------------------------------------------------- generated tables

def review():
    return json.loads((RES / "stage4/review_tables.json").read_text())


SET_ORDER = {"main": 0, "KL 1e-3": 1, "X1": 2, "Track S": 3}


def ordered(groups):
    return sorted(groups, key=lambda g: (SET_ORDER.get(g["set"], 9), ARMS.index(g["arm"]) if g["arm"] in ARMS else 99, -g["lr"]))


def arm_label(arm):
    return ARM_NAME.get(arm, arm)


def h4_section(rv):
    rows = []
    for g in ordered(rv["by_arm"]):
        if g["set"] not in ("main", "X1", "Track S"):
            continue
        rows.append([g["set"], f"{arm_label(g['arm'])} @ {g['lr']:.0e}", g["n"], arrow(*g["eval_len"], 1),
                     arrow(g["eval_maxlen"][0] * 100, g["eval_maxlen"][1] * 100, 2), arrow(*g["eval_rep"]),
                     arrow(*g["rep_after_marker_posthoc"])])
    return "\n".join([
        "### 6A. H4 (pre-registered): does RL repair a long / repetitive / non-stopping B? (generated)", "",
        "H4 asks whether, *if* B shows the Aleph-Alpha failure (long, repetitive, non-stopping outputs), RL fixes it. "
        "Read here for the first time, from the committed logs:",
        "- **length, max-length rate and repetition** from the eval at step 0 and step 300 (512 problems × 8 samples at T = 1);",
        "- **repetition after the answer marker** (EXTENSIONS_PREREG.md addition 4): computed post hoc from `rollouts.jsonl` "
        "(4 logged completions per step) for every run, over steps 1–25 vs 276–300, with the run's own marker and the SmolLM2 tokenizer.",
        "",
        "Means over seeds. Source: `results/stage4/review_tables.json` (`analysis/stage4_review.py`).", "",
        table(["set", "arm @ RL LR", "seeds", "response length (tokens) 0 → 300", "% hitting 256 tokens 0 → 300",
               "4-gram repetition, whole completion 0 → 300", "repetition after the marker, first → last 25 steps"], rows), "",
        "- **Before RL, B is not long, not non-stopping and not repetitive after its answer.**",
        "  - B's max-length rate is 0.24%, its length is the same as A's (≈ 119 tokens), and repetition after the marker is ≤ 2% for every arm.",
        "  - The pre-registered whole-completion repetition rate is ≈ 0.96 for **every** arm, A included. The fixed scratchpad repeats 4-grams by design, so this metric is saturated (review question Q2).",
        "- **So the failure H4 is conditioned on does not occur on these tasks, and H4 has nothing to test.**",
        "  - The arm with the most non-stopping outputs before RL is C (2.4%); RL brings every arm to ≤ 0.3%.",
        "  - On X1, ≈ 20% of samples hit the 256-token cap for every arm, before and after RL: sort 10 runs close to the length limit, as pre-registered.",
    ])


def dynamics_section(rv):
    rows = []
    for g in ordered(rv["by_arm"]):
        if g["set"] not in ("main", "X1", "KL 1e-3", "Track S"):
            continue
        e = g["entropy"]
        rows.append([g["set"], f"{arm_label(g['arm'])} @ {g['lr']:.0e}", f"{f(e[0], 4)} / {f(e[1], 4)} / {f(e[2], 4)}",
                     f(g["kl_last10"], 4), f(g["update_norm_300"], 2), arrow(*g["correct_frac"]), f(g["mixed_mean"]),
                     f(g["correct_mixed_mean"]), f(g["s_per_step"], 1)])
    return "\n".join([
        "### 6B. Training dynamics during GRPO (generated; descriptive, not a test)", "",
        f"![Training dynamics]({RAW}analysis/fig/stage4_dynamics.png)", "",
        "Per arm @ LR, means over seeds of the per-step training log (64 prompts × 8 rollouts):",
        "- **entropy:** mean token entropy of the rollouts over steps 1–10, 141–160 and 291–300;",
        "- **KL:** k3 estimate of KL(π_t ‖ π_0), mean of steps 291–300;",
        "- **update norm:** ‖θ_300 − θ_0‖;",
        "- **correct:** fraction of rollouts correct, steps 1–10 → 291–300;",
        "- **mixed:** fraction of prompts whose 8 rewards are not all equal, i.e. the prompts that carry a gradient;",
        "- **correct-mixed:** the same with correctness only (logged from wave 2 on).",
        "",
        table(["set", "arm @ RL LR", "entropy 1–10 / 141–160 / 291–300", "KL (291–300)", "update norm ‖θ_300 − θ_0‖",
               "correct 1–10 → 291–300", "mixed", "correct-mixed", "s / step"], rows), "",
        "- **Entropy:** A starts with 2× B's rollout entropy (0.064 vs 0.029) and falls to ≈ B's level by step 300 (0.016 vs 0.018). Every arm ends at 0.011–0.025 on the main tasks.",
        "- **KL:** A drifts ≈ 16× further from its start than B (0.023 vs 0.0014 at the picks). C drifts like A, and the decayed arms and D like B.",
        "- **The update norm is set by the RL LR** (≈ 4 at 3e-5, ≈ 1.6–2.1 at 1e-5), not by the arm.",
        "- **The KL estimate is noisy** (spikes in the figure). A @ 3e-6 has a higher late KL (0.054) than A @ 3e-5. Read KL only as orders of magnitude.",
    ])


def late_section(rv):
    rows = []
    for g in ordered(rv["by_arm"]):
        if g["set"] not in ("main", "X1", "KL 1e-3", "Track S"):
            continue
        tasks = ", ".join(f"{k} {f(v)}" for k, v in g["by_task_final"].items())
        late = g["late"]
        rows.append([g["set"], f"{arm_label(g['arm'])} @ {g['lr']:.0e}", arrow(g["pre"], g["final"]),
                     f"{f(late[0])} / {f(late[1])} / {f(late[2])}", f(late[2] - late[0], 3, True) if None not in late else "—",
                     arrow(g["pass8_pre"], g["pass8_final"]), arrow(g["greedy_pre"], g["greedy_final"]), tasks])
    return "\n".join([
        "### 6C. Learning curves, late-run trend, pass@8, greedy and per-task results (generated)", "",
        "**RL learning curves (eval pass@1 at T = 1 every 25 steps, mean over seeds):**", "",
        f"![RL learning curves of A, C, D and B]({RAW}analysis/fig/stage4_eval_curves.png)", "",
        f"![RL learning curves by cooldown length]({RAW}analysis/fig/stage4_dose_curves.png)", "",
        f"![RL learning curves on X1 and Track S]({RAW}analysis/fig/stage4_x1_tracks_curves.png)", "",
        "Means over seeds, on the eval set (512 problems; pass@1 and pass@8 from 8 samples at T = 1; greedy pass@1). "
        "Source: `results/stage4/review_tables.json`.", "",
        table(["set", "arm @ RL LR", "pass@1 0 → 300", "pass@1 at 200 / 250 / 300", "300 − 200", "pass@8 0 → 300",
               "greedy 0 → 300", "final pass@1 per task"], rows), "",
        "- **No arm has plateaued at step 300.** From step 200 to 300, A @ 3e-5 gains +0.027 and C @ 1e-5 +0.022, against B @ 1e-5's +0.009.",
        "  - The un-cooled arms are still climbing faster.",
        "  - Whether they would catch up with a longer run is not known: 300 steps is the pre-registered horizon (ProRL is the caveat).",
        "- **pass@8:** RL raises A's pass@8 from 0.56 to 0.93. B's is already 0.96 and barely moves (0.958 → 0.976 at 1e-5; 0.958 → 0.956 at 3e-5).",
        "  - pass@64 after RL was not measured, so expansion vs sharpening cannot be read beyond k = 8.",
        "- **Per task:** B's lead after RL is on both tasks (mul 3: 0.757 vs A's 0.673; sort 8: 0.930 vs 0.879).",
    ])


def measures_section():
    ma = json.loads((RES / "stage3/measures_all.json").read_text())
    spec = {}
    for seed in (0, 1, 2):
        for arm in ARMS:
            for p in (RES / f"stage3/measure-pod/n-s{seed}-{arm}/measure.json",
                      RES / f"stage3/measure-n-s{seed}/measure.json", RES / f"stage3/measure-colab/n-s{seed}-{arm}/measure.json"):
                if p.exists():
                    sp = (json.loads(p.read_text()).get("spectra") or {}).get(arm)
                    if sp:
                        spec[(seed, arm)] = sp["summary"]["all"]
                        break
    rows = []
    for r in sorted(ma["rows"], key=lambda r: (ARMS.index(r["arm"]), r["seed"])):
        w = r.get("density_wide") or {}
        dw = lambda s, k: f(w.get(s, {}).get(k), 1) if w.get(s) else "—"  # noqa: E731
        sp = spec.get((r["seed"], r["arm"]))
        rows.append([arm_label(r["arm"]), r["seed"], f"{f(r.get('trace'), 0)} ± {f(r.get('trace_se'), 1)}", f(r.get("lambda_max"), 2),
                     f(r.get("entropy"), 4), f(r.get("ece"), 4), f(r.get("base_task_pass1")),
                     " / ".join(f((r.get("density_prereg") or {}).get(s, {}).get("both"), 1) for s in ("0.001", "0.003", "0.01")),
                     f"{dw('0.03', 'both')} / {dw('0.1', 'both')} / {dw('0.3', 'both')}",
                     f"{dw('0.1', 'loss')} / {dw('0.1', 'task')}",
                     f(sp and sp["top_sv"], 2), f(sp and sp["stable_rank"], 1), f(sp and sp["effective_rank"], 0),
                     f(sp and sp["top1pct_energy"], 4)])
    interp = []
    for seed, v in sorted(ma.get("interpolation", {}).items()):
        for pair, x in v.items():
            ls = x["losses"]
            k = min(range(len(ls)), key=lambda i: ls[i])
            interp.append([seed, pair, f(ls[0], 4), f(ls[-1], 4), f"{f(ls[k], 4)} at α = {x['alphas'][k]:.1f}", f(x["barrier"], 4),
                           f(x["distance_l2"], 1), f(x["distance_rel"] * 100, 1) + "%"])
    return "\n".join([
        "### 6D. Pre-RL measurements of all 30 Track N models (generated)", "",
        "Source: `results/stage3/measures_all.json` (`analysis/measures_table.py`). Spectra: each model's `measure.json` (pod M, the launch pods, or Colab).",
        "- **Loss surface:** 8 fixed val_mix batches × 16 × 1,024 tokens.",
        "- **Trace:** Hutchinson, 20 Rademacher probes, ± standard error. **λ_max:** 20 power iterations.",
        "- **Entropy and ECE:** 2,000 held-out task solutions, teacher-forced.",
        "- **Density:** the fraction of noise draws that keep ≥ 90% of val-loss quality **and** ≥ 90% of greedy task pass@1 on 64 problems (`both`).",
        "  - Pre-registered σ: 20 draws. Wider σ (exploratory, amendment D1): 10 draws; measured on A, B, C and D only.",
        "- **Spectra:** means over the 2-D weight matrices.", "",
        table(["arm", "seed", "Hessian trace", "λ_max", "task-token entropy", "ECE", "greedy task pass@1 (64 problems)",
               "density both, σ 1e-3 / 3e-3 / 1e-2", "density both, σ 0.03 / 0.1 / 0.3", "σ 0.1: loss / task only",
               "top singular value", "stable rank", "effective rank", "top-1% energy share"], rows), "",
        "**Interpolation (pod M, 11 points, same tokens): every path lies on or below its chord.**", "",
        table(["seed", "path", "loss at start", "loss at B", "minimum", "barrier", "‖θ_B − θ_X‖", "relative to ‖θ_X‖"], interp),
    ])


def passk_section():
    rows = []
    for seed in (0, 1, 2):
        for arm in ARMS:
            p = RES / f"stage3/passk-colab/n-s{seed}-{arm}/calibration.json"
            if not p.exists():
                continue
            cells = {f"{c['kind']}-{c['size']}": c for c in json.loads(p.read_text())["cells"]}
            row = [arm_label(arm), seed]
            for cell in ("mul-3", "sort-8"):
                c = cells.get(cell, {})
                row += [f"{f(c.get('pass1'))} / {f(c.get('pass8'))} / {f(c.get('pass64'))}", f(c.get("pass1_greedy")),
                        f((c.get("max_len_frac") or 0) * 100, 2) + "%" if c else "—"]
            rows.append(row)
    x1 = []
    for lane in ("passkx1-colab", "passkx1-kaggle"):
        for arm in ("A", "B"):
            p = RES / f"stage3/{lane}/n-s0-{arm}/calibration.json"
            if p.exists():
                for c in json.loads(p.read_text())["cells"]:
                    x1.append([lane, arm, f"{c['kind']} {c['size']}", c.get("problems"), c.get("samples"),
                               f"{f(c.get('pass1'))} / {f(c.get('pass8'))} / {f(c.get('pass64'))}"])
    return "\n".join([
        "### 6E. Pre-RL pass@k of all 30 models on the frozen tasks (generated)", "",
        "Source: `results/stage3/passk-colab/n-s<k>-<arm>/calibration.json`. Colab T4, vLLM; test split, 256 problems × 64 samples per cell, T = 1, 256 new tokens; unbiased pass@k.", "",
        table(["arm", "seed", "mul 3: pass@1 / @8 / @64", "mul 3 greedy", "mul 3 % at max length", "sort 8: pass@1 / @8 / @64",
               "sort 8 greedy", "sort 8 % at max length"], rows), "",
        "**X1 cell check (seed 0, before any X1 run; EXTENSIONS_PREREG.md):**", "",
        table(["lane", "arm", "cell", "problems", "samples", "pass@1 / @8 / @64"], x1) if x1 else "(no files)",
    ])


def runs_appendix(rv):
    rows = []
    order = {"main": 0, "KL 1e-3": 1, "X1": 2, "Track S": 3}
    for r in sorted(rv["runs"], key=lambda r: (order.get(r["set"], 9), ARMS.index(r["arm"]) if r["arm"] in ARMS else 99,
                                               -r["lr"], r["seed"] if r["seed"] is not None else -1)):
        tasks = ", ".join(f"{k} {f(v)}" for k, v in r["by_task_final"].items())
        rows.append([r["run"], r["set"], arm_label(r["arm"]), "—" if r["seed"] is None else r["seed"], f"{r['lr']:.0e}", r["gpu"],
                     r["skipped"], arrow(r["pre"], r["final"]), f(r["delta"], 3, True), arrow(r["pass8_pre"], r["pass8_final"]),
                     arrow(r["pre_greedy"], r["final_greedy"]), tasks])
    return "\n".join([
        "## Appendix A. Every counted RL run (generated)", "",
        f"{rv['counted_runs']} runs. Not counted: {len(rv['not_counted'])}. Duplicates: {len(rv['duplicates'])}.",
        "- **Each run's folder:** `results/stage4/<lane>/<run>/` (config.json, eval.jsonl, steps.jsonl, rollouts.jsonl, segment.json).",
        "- **GPU:** `results/stage4/run_gpu.json`, else the lane's default.",
        "- **pass@1 and pass@8:** 8 samples at T = 1 on 512 problems; **greedy:** pass@1 greedy.", "",
        table(["run", "set", "arm", "seed", "RL LR", "GPU", "skipped steps", "pass@1 0 → 300", "Δ", "pass@8 0 → 300",
               "greedy 0 → 300", "final pass@1 per task"], rows),
    ])


def track_s_measure():
    """Track S measurement (A_S, B_S, Cx, Dx) when finished: results/stage3/track-s/measure-s-r2/measure_*.json."""
    d = RES / "stage3/track-s/measure-s-r2"
    rows, interp = [], []
    for name in ("A", "B", "Cx", "Dx"):
        p = d / f"measure_{name}.json"
        if not p.exists():
            rows.append([name + "_S" if name in ("A", "B") else name, "pending (running on the A100)", "", "", "", "", "", ""])
            continue
        m = json.loads(p.read_text())
        tr = (m.get("hessian_trace", {}).get(name) or {}).get("val_mix") or {}
        ev = (m.get("top_eigenvalue", {}).get(name) or {}).get("val_mix") or {}
        de = (m.get("density", {}).get(name) or {}).get("val_mix") or {}
        ee = m.get("entropy_ece", {}).get(name) or {}
        sp = ((m.get("spectra", {}).get(name) or {}).get("summary") or {}).get("all") or {}
        loss = (m.get("models", {}).get(name) or {}).get("losses", {}).get("val_mix")
        rows.append([name if name not in ("A", "B") else name + "_S", f(loss, 4), f"{f(tr.get('estimate'), 1)} ± {f(tr.get('stderr'), 1)}",
                     f(ev.get("estimate"), 2), " / ".join(f(s.get("density"), 1) for s in de.get("by_sigma", [])),
                     f(ee.get("mean_entropy"), 4), f(ee.get("ece"), 4),
                     f"{f(sp.get('top_sv'), 2)} / {f(sp.get('stable_rank'), 1)} / {f(sp.get('effective_rank'), 0)}"
                     + ("" if m["meta"].get("finished") else " (unfinished)")])
    p = d / "measure_interp.json"
    if p.exists():
        for k, v in json.loads(p.read_text()).get("interpolation", {}).items():
            x = v["by_loss_set"]["val_mix"]
            ls = x["losses"]
            interp.append([k, f(ls[0], 4), f(ls[-1], 4), f"{f(x['min_loss'], 4)} at α = {x['argmin_alpha']:.1f}", f(x["barrier"], 4),
                           f(v["distance_l2"], 1)])
    return "\n".join([
        "### Track S measurements (generated; A_S and B_S pre-registered, Cx and Dx exploratory)", "",
        "Source: `results/stage3/track-s/measure-s-r2/measure_<model>.json`, `measure_interp.json`. Azure A100, pod S's arguments, `--micro_batch 1` (memory only). "
        "Loss surface: 8 val_mix batches × 16 × 1,024 tokens. Trace: 20 probes. λ_max: 20 iterations. Density: σ 1e-3 / 3e-3 / 1e-2, loss condition. Entropy and ECE: 2,000 task solutions (`Final answer:`).", "",
        table(["model", "loss (measurement tokens)", "Hessian trace", "λ_max", "density σ 1e-3 / 3e-3 / 1e-2", "task-token entropy", "ECE",
               "spectra: top sv / stable rank / effective rank"], rows), "",
        table(["path", "loss at start", "loss at B_S", "minimum", "barrier", "‖θ_B − θ_X‖"], interp) if interp else "",
    ])


def figures_appendix(text):
    figs = sorted(p.name for p in (ROOT / "analysis/fig").glob("*.png"))
    shown = set(re.findall(r"!\[[^\]]*\]\([^)]*analysis/fig/([A-Za-z0-9_\-]+\.png)\)", text))
    out = ["## Appendix C. Every figure", "",
           "Each figure is regenerated from the logs by `analysis/figures.py` (and `fig_stage4_wave2.py`, `stage4_review.py`). "
           f"Figures already shown above: {len(shown & set(figs))} of {len(figs)}. The rest:", ""]
    for name in figs:
        if name in shown:
            continue
        out += [f"**{name}**", "", f"![{name}]({RAW}analysis/fig/{name})", ""]
    return "\n".join(out)


def include_sub(path):
    """A file as one H3 subsection of an appendix: its H1 becomes the H3, every deeper heading a bold line."""
    src = (ROOT / path).read_text()
    out, fence, titled = [], False, False
    for line in src.splitlines():
        if line.strip().startswith("```"):
            fence = not fence
            out.append(line)
            continue
        m = None if fence else re.match(r"^(#{1,6})\s+(.*)$", line)
        if m and len(m.group(1)) == 1 and not titled:
            out += [f"### {m.group(2)}", "", f"*Verbatim from [{path}]({BLOB}{path}).*"]
            titled = True
        elif m:
            out.append(f"**{m.group(2)}**")
        else:
            out.append(line)
    return absolutize("\n".join(out), str(Path(path).parent))


def verbatim_appendices():
    spec = include("EXPERIMENT_SPEC.md", "Appendix D. The experiment spec, verbatim (pre-registered hypotheses, arms, decision rule)")
    prereg = "\n\n".join(["## Appendix E. Pre-registration and amendment files, verbatim", "",
                           "Each file says what had been seen when it was written. Order: Stage 2, Stage 3, Stage 4."] +
                          [include_sub(p) for p in ("configs/stage2/LR_SWEEP_PREREG.md", "configs/stage3/MEASURE_AMENDMENTS.md",
                                                    "configs/stage3/TRACK_S_C_RERUN.md", "configs/stage4/RL_LR_PREREG.md",
                                                    "configs/stage4/EXTENSIONS_PREREG.md")])
    stage0b = include("analysis/STAGE0B_RUNPOD.md", "Appendix F. Stage 0b: rented-GPU benchmark and the Track N hardware decision")
    return "\n\n".join([spec, prereg, stage0b])


def links_appendix():
    return "\n".join([
        "## Appendix G. Where everything is", "",
        table(["What", "Where"], [
            ["Spec (pre-registered hypotheses, arms, decision rule)", f"[EXPERIMENT_SPEC.md]({BLOB}EXPERIMENT_SPEC.md)"],
            ["Stage write-ups", f"[analysis/]({TREE}analysis) STAGE1–4.md, STAGE3_S.md, [STAGE0_REPORT.md]({BLOB}STAGE0_REPORT.md)"],
            ["Pre-registrations and amendments", f"[configs/]({TREE}configs) (stage2/LR_SWEEP_PREREG.md, stage3/MEASURE_AMENDMENTS.md, stage3/TRACK_S_C_RERUN.md, stage4/RL_LR_PREREG.md, stage4/EXTENSIONS_PREREG.md)"],
            ["Every RL run's logs", f"[results/stage4/]({TREE}results/stage4) (sweep, wave2, colab, azure, kl)"],
            ["Stage 4 tables", f"[results/stage4/wave2_table.json]({BLOB}results/stage4/wave2_table.json), [review_tables.json]({BLOB}results/stage4/review_tables.json), [rl_lr_pick.json]({BLOB}results/stage4/rl_lr_pick.json)"],
            ["Pre-RL measurements", f"[results/stage3/measures_all.json]({BLOB}results/stage3/measures_all.json), measure-pod/, measure-n-s*/, measure-colab/"],
            ["Track S", f"[results/stage3/track-s/]({TREE}results/stage3/track-s)"],
            ["Every number of Stages 2–3 (generated)", f"[docs/NUMBERS.md]({BLOB}docs/NUMBERS.md) (Appendix B)"],
            ["Spec, pre-registrations, Stage 0b (verbatim)", "Appendices D, E, F"],
            ["Chronological log and live status", f"[docs/UPDATES.md]({BLOB}docs/UPDATES.md), [STATUS.md]({BLOB}STATUS.md)"],
            ["Track N model weights (all 10 arms × 3 seeds, public)", "[seed 0](https://www.kaggle.com/datasets/vivekgupta008/cooldown-phase1-n-s0-weights) · [seed 1](https://www.kaggle.com/datasets/vivekgupta008/cooldown-phase1-n-s1-weights) · [seed 2](https://www.kaggle.com/datasets/vivekgupta008/cooldown-phase1-n-s2-weights)"],
            ["RL-LR sweep notebooks (public)", "[part a](https://www.kaggle.com/code/gvivek008/cooldown-phase1-s4-sweep-w1a) · [part b](https://www.kaggle.com/code/vivekgupta008/cooldown-phase1-s4-sweep-w1b)"],
            ["Code: training / RL / measurement / tasks", f"[train/]({TREE}train), [rl/]({TREE}rl), [analysis/measure/]({TREE}analysis/measure), [tasks/]({TREE}tasks), [tests/]({TREE}tests)"],
        ]),
    ])


def main():
    rv = review()
    stage4 = include("analysis/STAGE4.md", "6. Stage 4 — RL (GRPO) on Track N")
    parts = [
        part("00_head.md"), part("01_design.md"), part("02_coverage.md"),
        include("STAGE0_REPORT.md", "3. Stage 0 — harness and verification"),
        include("analysis/STAGE1.md", "4. Stage 1 — data"),
        include("analysis/STAGE2.md", "5. Stage 2 — Track N LR sweep and stable runs"),
        include("analysis/STAGE3.md", "5b. Stage 3 — Track N arms, G1 gate, pre-RL measurements"),
        stage4, h4_section(rv), dynamics_section(rv), late_section(rv), measures_section(), passk_section(),
        include("analysis/STAGE3_S.md", "7. Track S — SmolLM2-135M (one seed)"),
        part("09_tail.md"),
        include("docs/PHASE15.md", "13. Phase 1.5 — the follow-up (2026-12-29/30): gates, verdict, every table"),
        include("docs/PHASE2_DESIGN.md", "14. Phase 2 design"),
        runs_appendix(rv),
    ]
    parts[0] += ("\n\n> **Phase 1.5** (2026-12-29/30, the follow-up the review asked for) is § 13 and the **Phase 2 design** "
                 "§ 14. Both are generated from the Phase 1.5 decision log (`results/phase15/decisions.jsonl`) by "
                 "`tools/build_phase15.py`; § 1–12 are Phase 1 as reviewed.")
    numbers = (ROOT / "docs/NUMBERS.md").read_text().replace("## Appendix: all numbers", "## Appendix B. Every number of Stages 2–3 (docs/NUMBERS.md, generated)", 1)
    numbers = re.sub(r"^### ", "**", numbers, flags=re.M)
    numbers = "\n".join(line + "**" if line.startswith("**N") and not line.endswith("**") else line for line in numbers.splitlines())
    parts.append(absolutize(numbers, "docs"))
    body = "\n\n".join(parts)
    body += "\n\n" + figures_appendix(body) + "\n\n" + verbatim_appendices() + "\n\n" + links_appendix() + "\n"
    out = ROOT / "docs/REVIEW.md"
    out.write_text(body)
    print(out, len(body.splitlines()), "lines", len(body), "chars")


if __name__ == "__main__":
    main()
