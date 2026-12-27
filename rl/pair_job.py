"""Two GRPO runs per Kaggle session, one per T4, resumable across 12-hour sessions (Stage 4 on free Kaggle).

    python -m rl.pair_job --jobs '[{"name": "rl-n-s0-A-lr1e-5", "init": "n-s0-stable.pt", "lr": 1e-5}, ...]' \
        --task_config <frozen task_config.json> --backend hf --out /kaggle/working [--max_minutes 650]

`init` is a file name looked up under /kaggle/input (the private weights datasets written by
train/export_kaggle.py, e.g. cooldown-phase1-n-s0-weights/n-s0-B.pt) or a path. A run resumes from its own earlier
segment when a previous kernel's output is attached as an input (/kaggle/input/**/<name>/), so a 300-step run that
does not fit one session continues in the next one. Each run gets its own GPU through CUDA_VISIBLE_DEVICES and its
own log file; the exit code is non-zero if either run failed. The backend must be the same for every arm compared.

More than two jobs form two lanes (jobs 0, 2, 4, ... on GPU 0; 1, 3, 5, ... on GPU 1) that run one after another
until the session's --max_minutes deadline. Each run gets the time left; a run that cannot start with at least
--min_start_minutes left is not started (the next session picks it up). A job whose earlier segment (in the inputs)
already finished is skipped, never retrained. A run that finishes in this session is pruned to its final weights
(the optimizer state, older checkpoints and the converted init are deleted), so a dozen runs fit Kaggle's 20 GB
output limit; an unfinished run keeps its checkpoints so the next session can resume it.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time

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


def finished_before(name):
    """True when an earlier segment of this run, attached as an input, already reached its last step."""
    for folder in previous_segment(name):
        seg = Path(folder) / "segment.json"
        if seg.exists() and json.loads(seg.read_text()).get("finished"):
            return True
    return False


def prune_finished(run_dir):
    """Keep a finished run's logs and final weights only. Returns the bytes freed; an unfinished run is untouched."""
    run_dir = Path(run_dir)
    seg = run_dir / "segment.json"
    if not seg.exists() or not json.loads(seg.read_text()).get("finished"):
        return 0
    freed = 0

    def drop(path):
        nonlocal freed
        if path.is_dir():
            freed += sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
            shutil.rmtree(path)
        elif path.exists():
            freed += path.stat().st_size
            path.unlink()

    ckpts = sorted(d for d in (run_dir / "checkpoints").glob("step_*") if d.is_dir()) if (run_dir / "checkpoints").exists() else []
    for old in ckpts[:-1]:
        drop(old)
    if ckpts:
        drop(ckpts[-1] / "trainer_state.pt")
    drop(run_dir / "init_hf")
    return freed


def run_lane(gpu, jobs, args, task_config, deadline, results):
    for job in jobs:
        name = job["name"]
        if finished_before(name):
            results[name] = {"status": "skipped: finished in an earlier session", "gpu": gpu}
            print(json.dumps({"gpu": gpu, "job": name, **results[name]}), flush=True)
            continue
        left = (deadline - time.monotonic()) / 60
        if left < args.min_start_minutes:
            results[name] = {"status": f"not started: {left:.0f} min left", "gpu": gpu}
            print(json.dumps({"gpu": gpu, "job": name, **results[name]}), flush=True)
            continue
        cmd = command(job, task_config, args.backend, args.out, round(left - args.save_margin_minutes, 1))
        print(json.dumps({"gpu": gpu, "job": name, "cmd": cmd}), flush=True)
        if args.dry_run:
            results[name] = {"status": "dry run", "gpu": gpu}
            continue
        Path(args.out).mkdir(parents=True, exist_ok=True)
        started = time.monotonic()
        with (Path(args.out) / f"{name}.log").open("w") as log:
            code = subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                  env={**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu), "PYTHONPATH": str(ROOT)}).returncode
        freed = prune_finished(Path(args.out) / name) if code == 0 else 0
        seg = Path(args.out) / name / "segment.json"
        finished = seg.exists() and json.loads(seg.read_text()).get("finished", False)
        results[name] = {"status": "ok" if code == 0 else "failed", "returncode": code, "gpu": gpu, "finished": finished,
                         "minutes": round((time.monotonic() - started) / 60, 1), "pruned_mb": round(freed / 1e6)}
        print(json.dumps({"gpu": gpu, "job": name, **results[name]}), flush=True)
        if code == 0 and not finished:
            break  # out of time: the rest of this lane waits for the next session


def lanes(jobs, n=2):
    return [jobs[i::n] for i in range(n)]


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", required=True, help="JSON list of {name, init, lr[, args]}; jobs alternate between the two GPUs")
    p.add_argument("--task_config", required=True)
    p.add_argument("--backend", default="hf", choices=("hf", "vllm"))
    p.add_argument("--out", default="/kaggle/working")
    p.add_argument("--max_minutes", type=float, default=650, help="Deadline for the whole session, from start")
    p.add_argument("--min_start_minutes", type=float, default=20)
    p.add_argument("--save_margin_minutes", type=float, default=6, help="Kept free per run for model load, the last eval and the save")
    p.add_argument("--dry_run", action="store_true")
    args = p.parse_args(argv)
    jobs = json.loads(args.jobs)
    if not jobs:
        raise SystemExit("no jobs")
    names = [j["name"] for j in jobs]
    if len(set(names)) != len(names):
        raise SystemExit("job names must be unique")
    task_config = find(args.task_config)
    deadline = time.monotonic() + 60 * args.max_minutes
    results = {}
    threads = [threading.Thread(target=run_lane, args=(gpu, lane, args, task_config, deadline, results))
               for gpu, lane in enumerate(lanes(jobs)) if lane]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    print(json.dumps({"results": results}), flush=True)
    return 1 if any(r.get("status") == "failed" for r in results.values()) else 0


if __name__ == "__main__":
    sys.exit(main())
