"""Phase 1.6 P3.2 (X1 on Azure ML, the human's call 2026-12-31 23:2x): seed an Azure ML lane's work folder from the Hub.

    python tools/p16_hub_seed.py --jobs '<json list>' --work /tmp/prerl

For each job of the lane: if its run folder has no checkpoint yet (a fresh node; a restarted, preempted job has
already copied its own synced checkpoints back), the newest ``runs/<name>/checkpoints/step_NNNNNN/`` on the public
Hub repo that has its optimizer state (``trainer_state.pt``) is copied in with the run's logs, exactly as the Colab
lanes restore (``tools/p16_colab_lane.restore``), so ``tools/colab_rl.py`` resumes that run where its Colab segments
stopped. A run with nothing on the Hub starts from step 0 as before. Reads only (no token needed).
"""
import argparse
import json
from pathlib import Path


def has_checkpoint(run_dir):
    return any(p.is_dir() and not p.name.endswith(".tmp") for p in (run_dir / "checkpoints").glob("step_*"))


def seed(jobs, work, api=None, restore=None):
    """{name: restored step or None or "local"} for the lane's jobs."""
    if restore is None:
        from tools.p16_colab_lane import restore
    if api is None:
        from huggingface_hub import HfApi
        api = HfApi()
    out = {}
    for job in jobs:
        name = job["name"]
        run_dir = Path(work) / "rl" / name
        if has_checkpoint(run_dir):
            out[name] = "local"
            continue
        out[name] = restore(api, name, run_dir)
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--jobs", required=True)
    p.add_argument("--work", required=True)
    a = p.parse_args(argv)
    jobs = json.loads(a.jobs)
    if not isinstance(jobs, list):
        return 0
    for name, step in seed(jobs, a.work).items():
        print(f"@@SEED {name}: {step if step is not None else 'nothing on the Hub (from step 0)'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
