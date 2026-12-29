"""W6 RL on the one Kaggle account (the human, 2026-12-29 13:5x: "use kaggle"): one T4 x 2 kernel per pretraining seed.

    python tools/p15_w6_kaggle.py --seed 4

Lane 0 runs B (1e-5, 1,500 steps); lane 1 runs D (3e-5, 300 steps) then C (3e-5, 1,500 steps): the jobs of
configs/phase15/jobs/50_w6_rl.json, unchanged, through tools/p15_two_lanes.py -> tools/colab_rl.py (the same rl.grpo
command as every other lane; weights from the seed's public Kaggle dataset). The kernel is added to
runs/kaggle15/plan_w6.json, which tools/p15_kaggle_watch.py --plan reads (it collects the results when the kernel ends
and releases any job it did not finish to the Azure queue). Exit 0 when the kernel was pushed.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "kaggle_harness"))
PLAN = ROOT / "runs/kaggle15/plan_w6.json"


def lanes_for(seed):
    jobs = {j["name"]: {k: v for k, v in j.items() if k not in ("gpu", "wave")}
            for j in json.loads((ROOT / "configs/phase15/jobs/50_w6_rl.json").read_text())}
    b, c, d = (jobs[f"rl-p15-w6-n-s{seed}-{a}"] for a in ("B-lr1e-5", "C-lr3e-5", "D-lr3e-5"))
    return [[b], [d, c]]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--seed", type=int, required=True)
    a = p.parse_args(argv)
    from push_job import build_job, push
    lanes = lanes_for(a.seed)
    slug = f"cooldown-p15-w6-s{a.seed}-rl"
    folder, kernel_id, item = build_job("first", slug, "tools.p15_two_lanes", ["--lanes", json.dumps(lanes)],
                                        pip=["vllm==0.35.0", "transformers==5.25.1"])
    push(folder, item)
    plan = json.loads(PLAN.read_text()) if PLAN.exists() else {"written": "W6 RL on Kaggle", "kernels": []}
    plan["kernels"].append({"account": "first", "user": item["username"], "slug": slug, "lanes": lanes,
                            "jobs": [j for lane in lanes for j in lane]})
    PLAN.parent.mkdir(parents=True, exist_ok=True)
    PLAN.write_text(json.dumps(plan, indent=1) + "\n")
    print(json.dumps({"pushed": kernel_id, "jobs": [j["name"] for lane in lanes for j in lane]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
