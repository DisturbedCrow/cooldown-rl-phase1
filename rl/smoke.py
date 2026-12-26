"""T4 smoke of the GRPO loop: 10 steps on SmolLM2-135M with each backend, and the step-time table.

Runs ``rl.grpo`` in fresh subprocesses, one per backend, on GPU 0: first
``hf`` with the image's PyTorch, then ``pip install`` of the pinned vLLM
(``kaggle_harness.vllm_probe.VLLM``), then ``vllm``. This process never imports
torch: installing vLLM replaces torch on disk, and STAGE0_REPORT showed vLLM
only works in a process that imports torch after the install. The two phases
therefore run on different torch builds (recorded in each run's config.json);
the comparison that matters is within a backend, and every arm of Stage 4 will
use one backend.

Per step the recipe is the real one (group 8 × 64 prompts = 512 rollouts, 256
new tokens, T = 1, micro-batched fp16 update); only the length (``--steps``)
and the eval size (``--eval-problems``, evals at step 0 and the last step) are
reduced. The tasks are a fixed uncalibrated smoke mix with 3 solved examples in
the prompt (SmolLM2-135M has never seen the format); the run is labelled
``smoke`` and its rewards are not a result. The vllm phase checks the weight
sync after every step (``sync_err``: mean |engine - policy| log-prob on 8
rollouts; ``sync_err_ref``: the same against θ_0) — **the vllm path and its
sync are untested until this smoke runs on a T4.**

Deliverable in ``--out`` (default /kaggle/working): step_time.json and
step_time.md (generate / train / sync seconds per step per backend, peak GPU
memory, eval seconds, a labelled projection for a 300-step run), plus hf/ and
vllm/ run folders (logs, config.json; checkpoints are saved and timed, then deleted unless
``--keep-checkpoints``) and one log file per phase.

Push it (never pushed by the agent; the account name is one in accounts.yaml):

    python kaggle_harness/push_job.py --account ACCOUNT --slug cooldown-phase1-rl-smoke \\
        --job rl.smoke --job-args '["--out", "/kaggle/working"]' --pip transformers==4.57.6 --push

On Colab, see colab/grpo_smoke.md. ``--dry-run`` prints the plan only.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import time

from kaggle_harness.vllm_probe import VLLM

ROOT = Path(__file__).resolve().parents[1]
MODEL = "HuggingFaceTB/SmolLM2-135M"
REVISION = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"  # = train/load.py TOKENIZER revision
SMOKE_TASKS = {"version": 1, "few_shot": 3, "few_shot_seed": 0, "smoke": True, "calibrated": False,
               "note": "fixed uncalibrated mix for the T4 smoke; not the frozen Stage 4 task config",
               "tasks": [{"kind": "add", "size": 2}, {"kind": "sub", "size": 2}, {"kind": "max", "size": 4},
                         {"kind": "min", "size": 4}, {"kind": "sort", "size": 3}, {"kind": "count", "size": 5}]}
PHASE_FIELDS = ("gen_s", "train_s", "sync_s", "step_s")


def grpo_command(args, backend, task_config):
    settings = [f"steps={args.steps}", f"eval_every={args.steps}", f"eval_problems={args.eval_problems}",
                "few_shot=3", "few_shot_seed=0", f"micro_batch={args.micro_batch}", f"gen_batch={args.gen_batch}",
                "sync_check_every=1", f"ckpt_every={args.steps}", "keep_checkpoints=1", "label=smoke"]
    return [sys.executable, "-m", "rl.grpo", "--init", args.model, "--revision", args.revision,
            "--task-config", str(task_config), "--lr", str(args.lr), "--backend", backend,
            "--out", str(Path(args.out) / backend), "--set", *settings]


def plan(args):
    """The phases in order: (name, command). vllm runs in a fresh process after its pip install."""
    task_config = Path(args.out) / "smoke_task_config.json"
    phases = []
    for backend in args.backends:
        if backend == "vllm":
            phases.append(("pip-vllm", [sys.executable, "-m", "pip", "install", "--quiet", args.vllm_pip]))
        phases.append((backend, grpo_command(args, backend, task_config)))
    return phases


def _rows(run_dir):
    path = Path(run_dir) / "steps.jsonl"
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()] if path.exists() else []


def backend_summary(run_dir, returncode=None, eval_problems=None, steps_full=300, eval_every_full=25,
                    eval_problems_full=512):
    """Timing and memory of one backend's smoke run; step 1 (warm-up) is excluded from the *_steady means."""
    run_dir = Path(run_dir)
    rows = _rows(run_dir)
    cfg = json.loads((run_dir / "config.json").read_text()) if (run_dir / "config.json").exists() else {}
    evals = [json.loads(x) for x in (run_dir / "eval.jsonl").read_text().splitlines() if x.strip()] \
        if (run_dir / "eval.jsonl").exists() else []
    out = {"ok": returncode in (0, None) and bool(rows), "returncode": returncode, "steps": len(rows),
           "backend": cfg.get("backend"), "versions": (cfg.get("run") or {}).get("versions")}
    if not rows:
        return out
    steady = rows[1:] or rows
    for key in PHASE_FIELDS:
        out[f"{key}_mean"] = statistics.mean(r[key] for r in rows)
        out[f"{key}_steady"] = statistics.mean(r[key] for r in steady)
    out["gen_tokens_per_s_steady"] = statistics.mean(r["gen_tokens"] / r["gen_s"] for r in steady if r["gen_s"])
    out["response_len_mean"] = statistics.mean(r["response_len"] for r in rows)
    out["max_len_frac_mean"] = statistics.mean(r["max_len_frac"] for r in rows)
    mems = [r.get("mem_alloc_gb") for r in rows if r.get("mem_alloc_gb") is not None]
    used = [r.get("mem_used_gb") for r in rows if r.get("mem_used_gb") is not None]
    out["peak_mem_alloc_gb"] = max(mems) if mems else None
    out["peak_mem_used_gb"] = max(used) if used else None
    errs = [r["sync_err"] for r in rows if r.get("sync_err") is not None]
    if errs:
        out["sync_err_max"] = max(errs)
        out["sync_err_ref_last"] = rows[-1].get("sync_err_ref")
    out["eval_s"] = [e.get("eval_s") for e in evals]
    out["first_sync_s"] = (cfg.get("run") or {}).get("first_sync_s")
    segment = run_dir / "segment.json"
    out["ckpt_seconds"] = json.loads(segment.read_text()).get("ckpt_seconds") if segment.exists() else None
    if evals and eval_problems:
        eval_full = statistics.mean(e["eval_s"] for e in evals) * eval_problems_full / eval_problems
        evals_full = steps_full // eval_every_full + 1
        out["projection"] = {
            "note": "projection, not a measurement: steady step time x steps + evals scaled linearly by problems",
            "eval_s_full": eval_full,
            "run_hours": (out["step_s_steady"] * steps_full + eval_full * evals_full) / 3600}
    return out


def markdown(summary):
    stub = any("stub" in str(b.get("backend", "")).lower() for b in summary["backends"].values())
    lines = [f"# GRPO T4 smoke: step time per backend{' (STUB GENERATOR - not a result)' if stub else ''}", "",
             summary["label"], "",
             "| backend | ok | steps | generate s | train s | sync s | step s | gen tok/s | peak alloc GB | "
             "peak used GB | eval s | projected 300-step h |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]

    def f(v, d=1):
        return "-" if v is None else f"{v:.{d}f}"

    for name, b in summary["backends"].items():
        evals = ", ".join(f(x) for x in b.get("eval_s") or []) or "-"
        lines.append(f"| {name} | {'yes' if b['ok'] else 'NO'} | {b['steps']} | {f(b.get('gen_s_steady'))} | "
                     f"{f(b.get('train_s_steady'))} | {f(b.get('sync_s_steady'), 2)} | {f(b.get('step_s_steady'))} | "
                     f"{f(b.get('gen_tokens_per_s_steady'), 0)} | {f(b.get('peak_mem_alloc_gb'), 2)} | "
                     f"{f(b.get('peak_mem_used_gb'), 2)} | {evals} | "
                     f"{f((b.get('projection') or {}).get('run_hours'), 2)} |")
    lines += ["", "Seconds are means over steps 2..N (step 1 is warm-up). Projection = steady step time x 300 + "
              "13 evals scaled to 512 problems; it is an estimate, not a measurement."]
    return "\n".join(lines) + "\n"


def gpu_name():
    if not shutil.which("nvidia-smi"):
        return None
    return subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                          capture_output=True, text=True, check=False).stdout.strip() or None


def write_summary(out, args, results):
    summary = {"label": f"Smoke: {args.model} 3-shot on a fixed uncalibrated task mix, {args.steps} steps at "
                        f"lr {args.lr}; timing and memory only, not an RL result.",
               "model": args.model, "revision": args.revision, "gpu": gpu_name(),
               "code_sha": subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                                          check=False).stdout.strip() or None,
               "phases": results, "backends": {}}
    for backend in args.backends:
        summary["backends"][backend] = backend_summary(Path(out) / backend, results.get(backend, {}).get("returncode"),
                                                       args.eval_problems)
    (Path(out) / "step_time.json").write_text(json.dumps(summary, indent=2) + "\n")
    (Path(out) / "step_time.md").write_text(markdown(summary))
    return summary


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out", default="/kaggle/working")
    p.add_argument("--steps", type=int, default=10)
    p.add_argument("--model", default=MODEL)
    p.add_argument("--revision", default=REVISION)
    p.add_argument("--backends", nargs="+", default=["hf", "vllm"], choices=("hf", "vllm"))
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--micro-batch", type=int, default=8)
    p.add_argument("--gen-batch", type=int, default=128)
    p.add_argument("--eval-problems", type=int, default=64)
    p.add_argument("--vllm-pip", default=VLLM)
    p.add_argument("--keep-checkpoints", action="store_true", help="keep the runs' checkpoints in --out")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args(argv)
    out = Path(args.out)
    phases = plan(args)
    if args.dry_run:
        print(json.dumps([{"phase": name, "cmd": cmd} for name, cmd in phases], indent=2))
        return 0
    out.mkdir(parents=True, exist_ok=True)
    (out / "smoke_task_config.json").write_text(json.dumps(SMOKE_TASKS, indent=2) + "\n")
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]}
    results, failed = {}, False
    try:
        for name, cmd in phases:
            start = time.monotonic()
            with (out / f"{name}.log").open("w") as log:
                code = subprocess.run(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
            results[name] = {"returncode": code, "seconds": time.monotonic() - start, "cmd": cmd}
            tail = (out / f"{name}.log").read_text().splitlines()[-25:]
            print(f"== {name}: exit {code} in {results[name]['seconds']:.0f} s\n" + "\n".join(tail), flush=True)
            failed |= code != 0
            if name == "pip-vllm" and code != 0:
                break  # no point starting the vllm phase without vLLM
    finally:
        summary = write_summary(out, args, results)
        if not args.keep_checkpoints:  # 0.5 GB of fp32 weights per backend; the smoke only needs their save time
            for backend in args.backends:
                shutil.rmtree(out / backend / "checkpoints", ignore_errors=True)
    print((out / "step_time.md").read_text())
    return 1 if failed or not all(b["ok"] for b in summary["backends"].values()) else 0


if __name__ == "__main__":
    sys.exit(main())
