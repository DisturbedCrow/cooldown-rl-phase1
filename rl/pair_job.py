"""Two GRPO runs per Kaggle session, one per T4, resumable across 12-hour sessions (Stage 4 on free Kaggle).

    python -m rl.pair_job --jobs '[{"name": "rl-n-s0-A-lr1e-5", "init": "n-s0-stable.pt", "lr": 1e-5}, ...]' \
        --task_config <frozen task_config.json> --backend hf --out /kaggle/working [--max_minutes 650]

`init` is a file name looked up under /kaggle/input (the private weights datasets written by
train/export_kaggle.py, e.g. cooldown-phase1-n-s0-weights/n-s0-B.pt) or a path. A run resumes from its own earlier
segment when a previous kernel's output is attached as an input (/kaggle/input/**/<name>/), so a 300-step run that
does not fit one session continues in the next one. Each run gets its own GPU through CUDA_VISIBLE_DEVICES and its
own log file; the exit code is non-zero if either run failed. The backend must be the same for every arm compared.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
INPUT = Path(os.environ.get("JOB_KAGGLE_ROOT", "/kaggle")) / "input"


def find(name, hub_ok=False):
    """A path, a file name under /kaggle/input, or (hub_ok) a public Hugging Face model id like org/name."""
    p = Path(name)
    if p.exists():
        return p
    hits = sorted(INPUT.rglob(Path(name).name)) if INPUT.exists() and "/" not in name else []
    if hits:
        return hits[0]
    if hub_ok and name.count("/") == 1 and not name.endswith((".pt", ".json")):
        return name  # rl.grpo loads hub ids itself; pass the revision in the job's "args"
    raise SystemExit(f"{name}: not found under {INPUT}")


def previous_segment(name):
    hits = sorted(INPUT.rglob(f"{name}/config.json")) if INPUT.exists() else []
    return [str(h.parent) for h in hits]


def command(job, task_config, backend, out, max_minutes, extra=()):
    cmd = [sys.executable, "-m", "rl.grpo", "--init", str(find(job["init"], hub_ok=True)), "--task-config", str(task_config),
           "--lr", str(job["lr"]), "--backend", backend, "--out", str(Path(out) / job["name"]),
           "--max_minutes", str(max_minutes), *extra, *job.get("args", [])]
    resume = previous_segment(job["name"])
    if resume:
        cmd += ["--resume_from", *resume]
    return cmd


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", required=True, help="JSON list of {name, init, lr[, args]} (at most 2: one per GPU)")
    p.add_argument("--task_config", required=True)
    p.add_argument("--backend", default="hf", choices=("hf", "vllm"))
    p.add_argument("--out", default="/kaggle/working")
    p.add_argument("--max_minutes", type=float, default=650)
    p.add_argument("--dry_run", action="store_true")
    args = p.parse_args(argv)
    jobs = json.loads(args.jobs)
    if not 1 <= len(jobs) <= 2:
        raise SystemExit("one or two jobs per session (one per T4)")
    task_config = find(args.task_config)
    procs = []
    for gpu, job in enumerate(jobs):
        cmd = command(job, task_config, args.backend, args.out, args.max_minutes)
        print(json.dumps({"gpu": gpu, "job": job["name"], "cmd": cmd}), flush=True)
        if args.dry_run:
            continue
        Path(args.out).mkdir(parents=True, exist_ok=True)
        log = (Path(args.out) / f"{job['name']}.log").open("w")
        procs.append((job["name"], subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                                    env={**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu),
                                                         "PYTHONPATH": str(ROOT)})))
    codes = {name: proc.wait() for name, proc in procs}
    print(json.dumps({"returncodes": codes}), flush=True)
    return max(codes.values() or [0])


if __name__ == "__main__":
    sys.exit(main())
