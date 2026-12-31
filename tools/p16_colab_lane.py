"""Phase 1.6 Part 3 on a Colab T4 (run INSIDE Colab by the lane notebook): durable 300-step segments on the Hub.

    python tools/p16_colab_lane.py --jobs rl-p16-d-n-s0-D-lr3e-5 ... [--hours 11.5]

Needs HF_TOKEN in the environment (the notebook reads it from Colab's Secrets panel; the token never appears in code
or output). For each job (a Part 3 rl job of configs/phase16/jobs, the same recipe as the VM lanes, A34):
  * skip it if the Hub's runs/<name>/segment.json says finished;
  * restore the newest checkpoint of runs/<name>/ on the Hub that has its optimizer state (trainer_state.pt), with the
    run's logs, so rl.grpo resumes the same run (same optimizer state, same prompt stream);
  * run rl.grpo (tools/colab_rl.py's command, rl.pair_job.command) for at most 300 steps (--max_steps_this_segment),
    then push the run folder (logs + every kept checkpoint; init_hf excluded) to the Hub; repeat until the run is
    finished or the session budget is spent. A disconnect loses at most one segment.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
HUB = "vivek008g/cooldown-rl-phase1-ckpts"
SEGMENT = 300


def log(msg):
    print(f"@@P16 {time.strftime('%H:%M:%S')} {msg}", flush=True)


def hub_files(api, name):
    return [f for f in api.list_repo_files(HUB) if f.startswith(f"runs/{name}/")]


def finished_on_hub(name):
    from huggingface_hub import hf_hub_download
    try:
        seg = json.loads(Path(hf_hub_download(HUB, f"runs/{name}/segment.json", force_download=True)).read_text())
        return bool(seg.get("finished"))
    except Exception:
        return False


def restore(api, name, run_dir):
    """Newest step_NNNNNN on the Hub with trainer_state.pt (+ the logs) into run_dir; returns the step or None."""
    from huggingface_hub import hf_hub_download
    files = hub_files(api, name)
    steps = sorted({int(f.split("/checkpoints/step_")[1].split("/")[0]) for f in files
                    if "/checkpoints/step_" in f and f.endswith("trainer_state.pt")})
    if not steps:
        return None
    step = steps[-1]
    run_dir.mkdir(parents=True, exist_ok=True)
    want = [f for f in files if f.startswith(f"runs/{name}/checkpoints/step_{step:06d}/")] + \
        [f"runs/{name}/{x}" for x in ("config.json", "steps.jsonl", "eval.jsonl", "rollouts.jsonl", "steps.csv")
         if f"runs/{name}/{x}" in files]
    for f in want:
        dest = run_dir / f[len(f"runs/{name}/"):]
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(hf_hub_download(HUB, f), dest)
    return step


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--jobs", nargs="+", required=True)
    p.add_argument("--hours", type=float, default=11.5)
    p.add_argument("--work", default="/content/p16")
    args = p.parse_args(argv)
    if not os.environ.get("HF_TOKEN"):
        raise SystemExit("HF_TOKEN is not set: add it in Colab's Secrets panel (key icon) with notebook access")
    from huggingface_hub import HfApi
    from p16_dispatch import p16_jobs
    from rl import pair_job
    from tools import colab_prerl as fetch
    from train.hub_store import open_store, push
    api, store = HfApi(), open_store(HUB, private=False)
    jobs = p16_jobs()
    started = time.monotonic()
    work = Path(args.work)
    fetch.WORK = work
    for name in args.jobs:
        job = jobs[name]
        if job.get("part") != 3 or job.get("kind", "rl") != "rl":
            raise SystemExit(f"{name}: a Colab lane takes Part 3 rl jobs only")
        if finished_on_hub(name):
            log(f"SKIP {name}: finished on the Hub")
            continue
        run_dir = work / "rl" / name
        if not (run_dir / "config.json").exists():
            log(f"{name}: restored step {restore(api, name, run_dir)} from the Hub")
        weights = fetch.weights(int(name.split("-n-s")[1].split("-")[0]), job["init"])
        task_config = ROOT / job["task_config"]
        while True:
            left = args.hours * 60 - (time.monotonic() - started) / 60
            if left < 90:
                log(f"{name}: {left:.0f} min left in this session, stopping before a new segment")
                return 0
            cmd = pair_job.command({**job, "init": str(weights)}, task_config, "vllm", work / "rl", round(left - 20, 1),
                                   extra=["--max_steps_this_segment", str(SEGMENT)])
            t = time.time()
            with open(work / f"{name}.log", "a") as fh:
                code = subprocess.run(cmd, cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT,
                                      env={**os.environ, "PYTHONPATH": str(ROOT)}).returncode
            seg = json.loads((run_dir / "segment.json").read_text()) if (run_dir / "segment.json").exists() else {}
            log(f"{name}: segment rc {code}, step {seg.get('step')}, finished {seg.get('finished')}, "
                f"{time.time() - t:.0f} s")
            if code != 0:
                log(f"{name}: FAILED (rc {code}); tail: {(work / f'{name}.log').read_text()[-1500:]}")
                return 1
            side = work / f"{name}.init_hf"  # the converted init is rebuilt by rl.grpo; never uploaded
            if (run_dir / "init_hf").exists():
                shutil.rmtree(side, ignore_errors=True)
                (run_dir / "init_hf").rename(side)
            try:
                uploaded, skipped = push(run_dir, store, name)
            finally:
                if side.exists():
                    side.rename(run_dir / "init_hf")
            log(f"{name}: pushed {len(uploaded)} files to the Hub ({len(skipped)} unchanged)")
            if seg.get("finished"):
                break
    log("ALL DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
