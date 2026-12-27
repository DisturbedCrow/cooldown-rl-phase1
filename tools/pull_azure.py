"""Copy finished Azure RL runs from the checkpoint repo into results/stage4/azure/<name>/ (small files only).

    python tools/pull_azure.py [--every 900]

train/rl_pod.py pushes each run folder to runs/<name>/ after it ends (pruned to final weights). This copies
config.json, segment.json, eval.jsonl, steps.jsonl and rollouts.jsonl of every run whose segment.json says finished,
plus each lane's log folder (runs/rl-pod-azure-*/), and never overwrites a copied run (results/ only grows).
"""
import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
DEST = ROOT / "results/stage4/azure"
SMALL = ("config.json", "segment.json", "eval.jsonl", "steps.jsonl", "rollouts.jsonl")


def once(repo):
    from huggingface_hub import HfApi, hf_hub_download
    api = HfApi()
    files = api.list_repo_files(repo)
    runs = sorted({f.split("/")[1] for f in files if f.startswith("runs/rl-") and f.endswith("/segment.json")
                   and not f.split("/")[1].startswith("rl-pod-")})
    new = []
    for name in runs:
        out = DEST / name
        if (out / "segment.json").exists():
            continue
        seg = json.loads(Path(hf_hub_download(repo, f"runs/{name}/segment.json")).read_text())
        if not seg.get("finished"):
            continue
        out.mkdir(parents=True, exist_ok=True)
        for f in SMALL:
            if f"runs/{name}/{f}" in files:
                (out / f).write_bytes(Path(hf_hub_download(repo, f"runs/{name}/{f}")).read_bytes())
        new.append(name)
    for f in files:  # lane logs (they grow; overwritten copies of logs only)
        if f.startswith("runs/rl-pod-azure-") and (f.endswith(".log") or f.endswith(".json")):
            local = DEST / "_lanes" / f.split("/", 1)[1]
            local.parent.mkdir(parents=True, exist_ok=True)
            local.write_bytes(Path(hf_hub_download(repo, f, force_download=True)).read_bytes())
    return {"time": time.strftime("%H:%M:%S"), "finished_on_hub": len(runs), "new": new}


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--repo", default="vivek008g/cooldown-rl-phase1-ckpts")
    p.add_argument("--every", type=float, default=0)
    args = p.parse_args(argv)
    while True:
        try:
            print(json.dumps(once(args.repo)), flush=True)
        except Exception as exc:
            print(json.dumps({"time": time.strftime("%H:%M:%S"), "error": f"{type(exc).__name__}: {exc}"[:300]}), flush=True)
        if not args.every:
            return
        time.sleep(args.every)


if __name__ == "__main__":
    main()
