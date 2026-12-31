"""Collects Phase 1.6 Colab-lane runs from the Hub (tools/p16_colab_lane.py pushes them): a run whose
runs/<name>/segment.json says finished has its small files copied to results/phase16/<wave>/<name>/ and is released
from runs/dispatch16/held_colab.json.

    python tools/p16_colab_collect.py [--release <name> ...]    # --release: give jobs back to the VM queue
"""
import argparse
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
HUB = "vivek008g/cooldown-rl-phase1-ckpts"
HELD = ROOT / "runs/dispatch16/held_colab.json"
SMALL = ("config.json", "segment.json", "eval.jsonl", "steps.jsonl", "rollouts.jsonl", "steps.csv")


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--release", nargs="*", default=[])
    a = p.parse_args(argv)
    from huggingface_hub import hf_hub_download
    from p16_dispatch import p16_jobs
    held = json.loads(HELD.read_text()) if HELD.exists() else {}
    for n in a.release:
        held.pop(n, None)
    jobs = p16_jobs()
    for name in list(held):
        try:
            seg = json.loads(Path(hf_hub_download(HUB, f"runs/{name}/segment.json", force_download=True)).read_text())
        except Exception:
            continue
        if not seg.get("finished"):
            continue
        dest = ROOT / "results/phase16" / jobs[name]["wave"] / name
        dest.mkdir(parents=True, exist_ok=True)
        for f in SMALL:
            try:
                shutil.copyfile(hf_hub_download(HUB, f"runs/{name}/{f}", force_download=True), dest / f)
            except Exception:
                pass
        (dest / "lane.json").write_text(json.dumps({"lane": f"colab:{held[name]}"}) + "\n")
        held.pop(name)
        print("collected", name)
    HELD.write_text(json.dumps(held, indent=1))
    print(json.dumps({"held_colab": sorted(held)}))


if __name__ == "__main__":
    main()
