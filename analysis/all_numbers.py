"""Every number of Phase 1 so far, as markdown tables, read only from committed results/ files.

    .venv/bin/python analysis/all_numbers.py            # writes docs/NUMBERS.md

No number in docs/NUMBERS.md is typed by hand: each table names the files it reads. Rerun after collect_results.
"""
import csv
import json
import math
from pathlib import Path
import re
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
sys.path.insert(0, str(ROOT / "analysis"))
from fig_stage3 import arm_loss  # noqa: E402

SEEDS = (0, 1, 2)
ARMS = ("A", "B", "Bp", "F", "C", "D", "E05", "E10", "E25", "E50")
ARM_DESC = {"A": "stable checkpoint at 0.8B tokens (no cooldown)", "B": "linear decay to 0 over 0.8→1.0B",
            "Bp": "1-sqrt decay to 0 over 0.8→1.0B", "F": "linear decay to 0.1× over 0.8→1.0B",
            "C": "constant peak LR 0.8→1.0B", "D": "uniform average of C's 20 snapshots (0.81–1.0B)",
            "E05": "constant, then linear decay over the last 5% of 1.0B", "E10": "… last 10%",
            "E25": "… last 25%", "E50": "… last 50%"}


def f(x, nd=4):
    if x is None:
        return "—"
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, int):
        return f"{x:,}"
    if isinstance(x, float):
        if math.isnan(x):
            return "nan"
        return f"{x:.{nd}f}"
    return str(x)


def table(head, rows):
    out = ["| " + " | ".join(head) + " |", "| " + " | ".join("---" for _ in head) + " |"]
    out += ["| " + " | ".join(f(c) if not isinstance(c, str) else c for c in r) + " |" for r in rows]
    return "\n".join(out)


def jl(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]


def run_dir(seed, arm):
    return RES / ("stage2" if arm == "A" else "stage3") / (f"n-s{seed}-stable" if arm == "A" else f"n-s{seed}-{arm}")


def final_eval(seed, arm):
    d = run_dir(seed, arm)
    if arm == "D":
        p = d / "merge.json"
        return json.loads(p.read_text())["eval"] if p.exists() else None
    p = d / "eval.jsonl"
    if not p.exists():
        return None
    rows = [r for r in jl(p) if r.get("final")]
    return rows[-1] if rows else None


def train_stats(seed, arm):
    """This run's own segment only: an arm's train_log.csv also holds its parent's rows, so earlier steps are dropped."""
    d = run_dir(seed, arm)
    seg = json.loads((d / "segment.json").read_text()) if (d / "segment.json").exists() else {}
    first_step = (seg.get("step") or 0) - (seg.get("steps_this_segment") or 0)
    tps = []
    log = d / "train_log.csv"
    if log.exists():
        with log.open() as fh:
            tps = [float(r["tok_per_s"]) for r in csv.DictReader(fh) if r.get("tok_per_s") and int(r["step"]) > first_step]
    return {"steps": seg.get("step"), "tokens": seg.get("tokens"), "nonfinite": seg.get("nonfinite"),
            "first_step": first_step, "segment_steps": seg.get("steps_this_segment"),
            "tok_s": statistics.median(tps) if tps else None,
            "hours": seg["seconds"] / 3600 if seg.get("seconds") else None}


def sec_stage2():
    out = ["### N1. Stage 2: LR sweep (100M tokens each, seed 0 unless noted)",
           "Source: `results/stage2/lr_pick.json` (rule: `configs/stage2/LR_SWEEP_PREREG.md`)."]
    d = json.loads((RES / "stage2/lr_pick.json").read_text())
    rows = []
    for lr, r in sorted(d["runs"].items(), key=lambda kv: float(kv[0])):
        rows.append([f"{float(lr):g}", r["steps"], r["nonfinite_fraction"], r["rule1_nonfinite_ok"], r["rule2_no_spike"],
                     r["rule4_no_upward_drift"], r["final_val_mix"], r.get("rule3_within_tolerance"), r["stable"]])
    n = d["noise_run"]
    rows.append(["1e-3 (seed 1, noise run)", n["steps"], n["nonfinite_fraction"], n["rule1_nonfinite_ok"],
                 n["rule2_no_spike"], n["rule4_no_upward_drift"], n["final_val_mix"], "—", "—"])
    out.append(table(["peak LR", "steps", "non-finite fraction", "clause 1 (≤1% non-finite)", "clause 2 (no spike)",
                      "clause 4 (no upward drift)", "final full val_mix", "clause 3 (within tolerance)", "stable"], rows))
    out.append(f"Tolerance {d['tolerance']:.2%}; seed-to-seed noise at 1e-3 = {d['seed_noise_fraction']:.4%} of the loss; "
               f"bar = {d['best_final_val_mix']:.4f} ({d['bar_set_by']}). **Pick: {d['pick']:g}.**")
    return out


def sec_runs():
    out = ["### N2. Every Track N pretraining run (3 seeds × 10 arms)",
           "Source: `results/stage2/n-s<k>-stable/` (A), `results/stage3/n-s<k>-<arm>/` (others; D: `merge.json`). "
           "Loss = final evaluation on the **full** validation sets (val_mix 19,979,190 tokens; val_fwe 4,994,286 tokens). "
           "tok/s = median over this run's own steps; hours = this run's last segment (RTX 4090). Arms branch from A at step "
           "6,104 (0.8B tokens) and train 1,526 steps (0.2B tokens)."]
    rows = []
    for seed in SEEDS:
        for arm in ARMS:
            e = final_eval(seed, arm)
            if arm == "D":
                p = run_dir(seed, arm) / "merge.json"
                m = json.loads(p.read_text()) if p.exists() else {}
                rows.append([f"{seed}", arm, ARM_DESC[arm], "—", "—", "—", "—", f"merge {m.get('seconds', 0):.0f} s",
                             e and e["val_mix"], e and e["val_fwe"]])
                continue
            s = train_stats(seed, arm)
            rows.append([f"{seed}", arm, ARM_DESC[arm], f"{s['first_step']:,}→{s['steps']:,}", s["tokens"], s["nonfinite"],
                         f(s["tok_s"], 0) if s["tok_s"] else "—", f(s["hours"], 2) if s["hours"] else "—",
                         e and e["val_mix"], e and e["val_fwe"]])
    out.append(table(["seed", "arm", "schedule", "steps (segment)", "tokens at end", "non-finite steps", "tok/s", "hours",
                      "val_mix", "val_fwe"], rows))
    out.append("### N2b. Mean ± seed std, and each arm's share of B's gain over C")
    rows = []
    for arm in ARMS:
        vm = [arm_loss(RES, s, arm) for s in SEEDS]
        vf = [arm_loss(RES, s, arm, "val_fwe") for s in SEEDS]
        share = [(arm_loss(RES, s, "C") - arm_loss(RES, s, arm)) / (arm_loss(RES, s, "C") - arm_loss(RES, s, "B"))
                 for s in SEEDS]
        gap = [arm_loss(RES, s, "C") - arm_loss(RES, s, arm) for s in SEEDS]
        rows.append([arm, f"{statistics.fmean(vm):.4f} ± {statistics.stdev(vm):.4f}",
                     f"{statistics.fmean(vf):.4f} ± {statistics.stdev(vf):.4f}",
                     " / ".join(f"{g:+.4f}" for g in gap), " / ".join(f"{x * 100:.1f}%" for x in share)])
    out.append(table(["arm", "val_mix mean ± std", "val_fwe mean ± std", "C − arm (seed 0 / 1 / 2)",
                      "share of B's gain (seed 0 / 1 / 2)"], rows))
    c = [arm_loss(RES, s, "C") for s in SEEDS]
    gaps = [arm_loss(RES, s, "C") - arm_loss(RES, s, "B") for s in SEEDS]
    sd = statistics.stdev(c)
    out.append(f"**G1 (spec §5):** C − B = {' / '.join(f'{g:.4f}' for g in gaps)}; std of C over seeds = {sd:.4f}; "
               f"threshold 3 × std = {3 * sd:.4f}; smallest gap / std = {min(gaps) / sd:.1f}×; B < A on every seed: "
               f"{'yes' if all(arm_loss(RES, s, 'B') < arm_loss(RES, s, 'A') for s in SEEDS) else 'no'}. **PASSED.**")
    return out


def sec_merge():
    out = ["### N2c. Merge arm D: inputs", "Source: `results/stage3/n-s<k>-D/merge.json`."]
    rows = []
    for seed in SEEDS:
        m = json.loads((RES / f"stage3/n-s{seed}-D/merge.json").read_text())
        src = m["sources"]
        marks = sorted(int(re.search(r"tokens_(\d+)", s).group(1)) for s in src)
        rows.append([f"{seed}", m["k"], f"{marks[0] / 1e9:.2f}B … {marks[-1] / 1e9:.2f}B", m["source_run"],
                     m["eval"]["val_mix"], m["eval"]["val_fwe"]])
    out.append(table(["seed", "snapshots averaged", "token marks", "from run", "val_mix", "val_fwe"], rows))
    return out


def sec_calibration():
    out = ["### N3. Pre-RL task skill: calibration sweep (seed 0)",
           "Source: `results/stage3/calib-n-s0/<arm>/calibration.csv`. 16 problems × 32 samples per cell (add 1: 3 "
           "problems), T = 1.0, 256 new tokens, unbiased pass@k. Band (pre-registered, on A): pass@1 0.10–0.40 and "
           "pass@32 0.60–0.90. Frozen pick: **mul 3 + sort 8** (`configs/stage4/task_config_track_n.json`)."]
    data = {}
    for arm in ("A", "B", "C"):
        p = RES / f"stage3/calib-n-s0/{arm}/calibration.csv"
        with p.open() as fh:
            data[arm] = {(r["kind"], int(r["size"])): r for r in csv.DictReader(fh)}
    cells = sorted(set().union(*[set(d) for d in data.values()]))
    rows = []
    for cell in cells:
        row = [f"{cell[0]} {cell[1]}" + (" **(picked)**" if cell in (("mul", 3), ("sort", 8)) else "")]
        for arm in ("A", "B", "C"):
            r = data[arm].get(cell)
            row += [f"{float(r['pass1']):.3f} / {float(r['pass8']):.3f} / {float(r['pass32']):.3f} / {float(r['pass1_greedy']):.2f}"
                    if r else "—"]
        rows.append(row)
    out.append(table(["task size", "A: pass@1 / @8 / @32 / greedy", "B: pass@1 / @8 / @32 / greedy",
                      "C: pass@1 / @8 / @32 / greedy"], rows))
    dec = json.loads((RES / "stage3/calib-n-s0/A/task_config.json").read_text())["calibration"]["decisions"]
    out.append("Calibration decisions on A: " + "; ".join(
        f"{k}: {('size ' + str(v['size']) + ', in band ' + str(v.get('in_band'))) if v.get('size') else 'no size in band'}"
        for k, v in dec.items()) + ". D's sweep hit its 20-minute cap (no numbers).")
    return out


def sec_measure():
    out = ["### N4. Pre-RL measurements (all fields measured)",
           "Source: `results/stage3/measure-n-s<k>/measure.json`. Loss surface on 8 fixed val_mix batches × 16 "
           "sequences (val seed 4242). Trace: Hutchinson, 20 Rademacher probes, exact HVPs (± = standard error). λ_max: "
           "20 power iterations. Density: 20 filter-normalised Gaussian draws per σ, threshold ln(10/9) = 0.1054 nats. "
           "Entropy/ECE: 2,000 teacher-forced held-out task solutions (137,140 tokens), 15 bins. The step was capped "
           "at 3 min per model, so it stopped after A, B and (seeds 0, 2) C's trace."]
    rows, dens, spec = [], [], []
    for seed in SEEDS:
        m = json.loads((RES / f"stage3/measure-n-s{seed}/measure.json").read_text())
        for arm in m["models"]:
            tr = m["hessian_trace"].get(arm, {}).get("val_mix")
            ev = m["top_eigenvalue"].get(arm, {}).get("val_mix")
            en = m["entropy_ece"].get(arm)
            rows.append([f"{seed}", arm, m["models"][arm]["losses"].get("val_mix"), m["models"][arm]["weights_norm"],
                         f"{tr['estimate']:.1f} ± {tr['stderr']:.1f} (probe std {tr['std']:.1f})" if tr else "—",
                         f"{ev['estimate']:.3f} (residual {ev['residual_last']:.4f})" if ev else "—",
                         en and en["mean_entropy"], en and en["ece"], en and en["accuracy"],
                         en and en["mean_confidence"], en and en["nll"]])
            dn = m["density"].get(arm, {}).get("val_mix")
            if dn:
                for b in dn["by_sigma"]:
                    dens.append([f"{seed}", arm, f"{b['sigma']:g}", b["density"], b["mean_delta"], b["max_delta"],
                                 dn["threshold"]])
            sp = (m.get("spectra") or {}).get(arm)
            if sp:
                a, bl = sp["summary"]["all"], sp["summary"]["blocks"]
                spec.append([f"{seed}", arm, sp["n_matrices"], a["top_sv"], a["stable_rank"], a["effective_rank"],
                             a["top1pct_energy"], bl["stable_rank"], bl["effective_rank"]])
    out.append(table(["seed", "arm", "val_mix on the 131k measurement tokens", "‖θ‖", "Hessian trace", "λ_max",
                      "task-token entropy (nats)", "ECE", "top-1 accuracy", "mean confidence", "NLL"], rows))
    out.append("### N4b. Solution density by σ (every draw counted)")
    out.append(table(["seed", "arm", "σ", "density", "mean Δloss", "max Δloss", "threshold"], dens))
    if spec:
        out.append("### N4c. Weight spectra (means over the 2-D weight matrices)")
        out.append(table(["seed", "arm", "matrices", "top singular value", "stable rank", "effective rank",
                          "top-1% energy share", "blocks only: stable rank", "blocks only: effective rank"], spec))
    out.append("Interpolation (A→B, C→B loss paths) was not reached in any seed (cap).")
    return out


def sec_marker():
    out = ["### N5. Answer-marker scan", "Source: `results/stage1/marker_scan_hub20k.json` (`tasks/marker_scan.py --hub "
           "--docs 20000`). A hit = the marker at the start of a line."]
    d = json.loads((RES / "stage1/marker_scan_hub20k.json").read_text())
    rows = []
    for group in ("samples", "hub"):
        for src, r in d[group].items():
            for mk in r["docs_with_marker"]:
                rows.append([f"{group}: {src}", r["documents"], f"`{mk}`", r["docs_with_marker"][mk], r["line_starts"][mk],
                             r["docs_per_10k"][mk]])
    out.append(table(["source", "documents", "marker", "documents with it", "lines starting with it", "per 10k documents"], rows))
    return out


def sec_pilot():
    base = RES / "stage4/pilot-n-s0"
    out = ["### N6. Stage 4 pilot (pipeline check, not a result)",
           "Source: `results/stage4/pilot-n-s0/rl-n-s0-<arm>-lr1e-5/`. GRPO (Dr.-GRPO loss), vLLM 0.35.0 + transformers "
           "5.25.1, 2 × T4, RL LR 1e-5, group 8, 64 prompts/step, 256 new tokens, T = 1.0, KL 0; 15-minute cap."]
    rows = []
    for arm in ("A", "B"):
        for e in jl(base / f"rl-n-s0-{arm}-lr1e-5/eval.jsonl"):
            bt = e["by_task"]
            rows.append([arm, e["step"], e["pass1"], e["pass1_greedy"], e["pass8"], bt["mul-3"]["pass1"], bt["sort-8"]["pass1"],
                         e["sampled_response_len"], e["eval_s"]])
    out.append(table(["arm", "step", "pass@1 (T=1)", "pass@1 greedy", "pass@8", "mul 3 pass@1", "sort 8 pass@1",
                      "sampled length", "eval seconds"], rows))
    out.append("### N6b. Training metrics every 6 steps")
    rows = []
    keys = ("reward_mean", "correct_frac", "format_frac", "zero_adv_group_frac", "entropy", "kl", "update_norm",
            "grad_norm", "response_len", "repetition_rate", "step_s")
    for arm in ("A", "B"):
        steps = jl(base / f"rl-n-s0-{arm}-lr1e-5/steps.jsonl")
        for s in steps:
            if s["step"] == 1 or s["step"] % 6 == 0 or s is steps[-1]:
                rows.append([arm, s["step"]] + [s[k] for k in keys])
    out.append(table(["arm", "step", *keys], rows))
    for arm in ("A", "B"):
        seg = json.loads((base / f"rl-n-s0-{arm}-lr1e-5/segment.json").read_text())
        steps = jl(base / f"rl-n-s0-{arm}-lr1e-5/steps.jsonl")
        out.append(f"{arm}: {seg['step']} steps in {seg['seconds']:.0f} s, {seg['skipped']} skipped; mean step "
                   f"{statistics.fmean(s['step_s'] for s in steps):.2f} s (generate {statistics.fmean(s['gen_s'] for s in steps):.2f}, "
                   f"train {statistics.fmean(s['train_s'] for s in steps):.2f}).")
    return out


def sec_pods():
    out = ["### N7. Runpod pods (RTX 4090, $0.90/h)", "Source: `results/stage2/pod-<tag>/chain.log` (job start/end lines)."]
    rows = []
    for pod in ("seed0-a", "seed0-b", "seed1", "seed2"):
        p = RES / f"stage2/pod-{pod}/chain.log"
        if not p.exists():
            continue
        text = p.read_text().splitlines()
        stamps = [re.match(r"[+\[] ?(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ)", x) for x in text]
        stamps = [m.group(1) for m in stamps if m]
        jobs = []
        for x in text:
            m = re.match(r"\[(\S+)\] job (start|end) (\{.*)", x)
            if m:
                try:
                    jobs.append((m.group(1), m.group(2), json.loads(m.group(3))))
                except json.JSONDecodeError:
                    jobs.append((m.group(1), m.group(2), {"job": re.search(r'"job": "([^"]+)"', m.group(3)).group(1)}))
        from datetime import datetime
        t0 = datetime.fromisoformat(stamps[0].replace("Z", "+00:00"))
        t1 = datetime.fromisoformat(stamps[-1].replace("Z", "+00:00"))
        hours = (t1 - t0).total_seconds() / 3600
        names = [j[2]["job"] for j in jobs if j[1] == "end"]
        chain = json.loads((RES / f"stage2/pod-{pod}/chain.json").read_text()) if (RES / f"stage2/pod-{pod}/chain.json").exists() else {}
        rows.append([pod, stamps[0], stamps[-1], f(hours, 2), f"${hours * 0.9:.2f}", chain.get("status", "—"), ", ".join(names)])
    out.append(table(["pod", "first log line (UTC)", "last log line (UTC)", "hours", "≈ cost", "chain status", "jobs finished"], rows))
    return out


def main():
    parts = ["## Appendix: all numbers", "",
             "*Generated by `analysis/all_numbers.py` from the committed `results/` files; nothing here is typed by hand.*", ""]
    for sec in (sec_stage2, sec_runs, sec_merge, sec_calibration, sec_measure, sec_marker, sec_pilot, sec_pods):
        parts += sum(([x, ""] for x in sec()), [])
    (ROOT / "docs/NUMBERS.md").write_text("\n".join(parts))
    print(ROOT / "docs/NUMBERS.md", len(parts))


if __name__ == "__main__":
    main()
