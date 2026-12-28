"""RL overflow on a Runpod 4090 (round-2 prompt §2.4): a 10-step timing probe, or wave-2/X1 runs.

    python -m train.rl_pod --probe --hub_repo vivek008g/cooldown-rl-phase1-ckpts --pod_tag rl-probe
    python -m train.rl_pod --jobs '<pair_job JSON list>' --hub_repo ... --pod_tag rl-1

Started by runpod/track_n.sh with POD_PLAN=rl (RL_JOBS holds the job list; empty = probe).

- **probe:** rl.grpo on seed-0 A (n-s0-stable.pt) at RL LR 1e-5 for 10 steps (`--set steps=10 eval_every=0`; a
  separate output folder, never a result) → seconds per step on this GPU, written to runs/rl-pod-<tag>/probe.json.
- **runs:** tools/colab_rl.py's loop: for each job, the exact rl/pair_job.py command (same recipe and seeds as the
  Kaggle lanes), skipping a job already finished anywhere (GitHub master). After each run its small files and its
  final checkpoint folder are pushed to the Hub (runs/rl-<name>/).

Weights come anonymously from the public Kaggle datasets (tools/colab_prerl.py).
"""
import argparse
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def probe(work, task_config, steps=10):
    from tools import colab_prerl as fetch
    fetch.WORK = Path(work)
    init = fetch.weights(0, "n-s0-stable.pt")
    out = Path(work) / "probe"
    cmd = [sys.executable, "-m", "rl.grpo", "--init", str(init), "--task-config", str(task_config), "--lr", "1e-05",
           "--backend", "vllm", "--out", str(out), "--set", f"steps={steps}", "eval_every=0"]
    t = time.time()
    code = subprocess.run(cmd, cwd=ROOT, env={**os.environ, "PYTHONPATH": str(ROOT)}).returncode
    rows = [json.loads(l) for l in (out / "steps.jsonl").read_text().splitlines()] if (out / "steps.jsonl").exists() else []
    later = [r["step_s"] for r in rows if r.get("step_s") and r["step"] > 2]  # step 1-2 include compile/warm-up
    return {"returncode": code, "wall_seconds": time.time() - t, "steps": len(rows),
            "seconds_per_step_after_step2": statistics.fmean(later) if later else None,
            "gen_s": statistics.fmean(r["gen_s"] for r in rows[2:]) if len(rows) > 2 else None,
            "train_s": statistics.fmean(r["train_s"] for r in rows[2:]) if len(rows) > 2 else None,
            "gpu": subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True,
                                  text=True).stdout.strip()}


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--probe", action="store_true")
    p.add_argument("--jobs", default="")
    p.add_argument("--hub_repo")
    p.add_argument("--pod_tag", default="rl")
    p.add_argument("--work", default="/workspace/prerl")
    p.add_argument("--task_config", default="configs/stage4/task_config_track_n.json")
    args = p.parse_args(argv)
    folder = Path(args.work) / f"rl-pod-{args.pod_tag}"
    folder.mkdir(parents=True, exist_ok=True)
    store = None
    if args.hub_repo:
        from train.hub_store import open_store
        store = open_store(args.hub_repo, private=True)
    from train.hub_store import push
    if args.probe or not args.jobs.strip():
        r = probe(args.work, ROOT / args.task_config)
        (folder / "probe.json").write_text(json.dumps(r, indent=1) + "\n")
        print("PROBE", json.dumps(r), flush=True)
        if store:
            push(folder, store, folder.name)
        return 0 if r["returncode"] == 0 else 1
    from tools import colab_rl
    jobs = json.loads(args.jobs)
    status = 0
    for job in jobs:
        rc = colab_rl.main(["--jobs", json.dumps([job]), "--task_config", args.task_config, "--work", args.work])
        run = Path(args.work) / "rl" / job["name"]
        from rl.pair_job import prune_finished
        if not job.get("keep_state"):  # Phase 1.5 W3c jobs keep every checkpoint and the optimizer state
            prune_finished(run)  # a finished run keeps its logs and final weights only (as on Kaggle); unfinished: untouched
        log = Path(args.work) / "rl" / f"{job['name']}.log"
        if log.exists():
            (folder / log.name).write_text(log.read_text()[-20000:])
        for what, name in ((run, job["name"]), (folder, folder.name)):
            if store and what.is_dir():
                try:  # the run is complete on this disk either way; the dispatcher also copies it from here
                    push(what, store, name)
                except Exception as exc:
                    print(f"HUB PUSH FAILED {name}: {type(exc).__name__}: {str(exc)[:200]}", flush=True)
        status = status or (rc or 0)
    return status


if __name__ == "__main__":
    sys.exit(main())
