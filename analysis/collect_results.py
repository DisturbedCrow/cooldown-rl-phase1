"""Copy the small files of finished Track N runs from the checkpoint store into results/ for committing.

    .venv/bin/python analysis/collect_results.py --hub_repo vivek008g/cooldown-rl-phase1-ckpts [--results results]

Sweep and stable runs go to results/stage2/<job>/, arms (B, C, D, ...) to results/stage3/<job>/, the LR pick to
results/stage2/lr_pick.json, pod folders to results/stage2/pod-<tag>/. Checkpoints, snapshots and model weights
(*.pt, *.safetensors) never leave the store; everything else does (train_log.csv, eval.jsonl, segment.json,
config.json, job_config.json, ckpt.json, stdout.log, stability.json, snapshot_evals.jsonl, merge.json, gpu.csv, ...).
These are the committed logs analysis/figures.py and analysis/fig_stage2.py regenerate every figure from.
"""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
HEAVY = (".pt", ".safetensors", ".bin")


def stage_of(run):
    if run.startswith("n-sweep-") or run.endswith("-stable") or run.startswith("pod-") or run == "stage2-lr-pick":
        return "stage2"
    return "stage3"


def collect(store, results):
    results = Path(results)
    copied = []
    runs = sorted({p.split("/")[1] for p in store.list("runs") if p.count("/") >= 2})
    for run in runs:
        if run.startswith("_"):
            continue
        for remote in store.list(f"runs/{run}"):
            rel = Path(remote).relative_to(f"runs/{run}")
            if rel.suffix in HEAVY or "snapshots" in rel.parts:
                continue
            if run == "stage2-lr-pick":
                local = results / "stage2" / rel.name
            else:
                local = results / stage_of(run) / run / rel
            store.download(remote, local)
            copied.append(str(local))
    return copied


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--hub_repo", default="vivek008g/cooldown-rl-phase1-ckpts")
    p.add_argument("--results", default=str(ROOT / "results"))
    args = p.parse_args()
    from train.hub_store import open_store
    copied = collect(open_store(args.hub_repo), args.results)
    print(json.dumps({"copied": len(copied), "files": copied}, indent=2))


if __name__ == "__main__":
    main()
