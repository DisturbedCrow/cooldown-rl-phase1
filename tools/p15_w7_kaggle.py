"""W7 RL-seed replicates on the one Kaggle account (PREREG A24; the human 2026-12-29: restore A20's dropped RL seeds on
idle GPUs): one T4 x 2 kernel, lane 0 and lane 1 each one run of configs/phase15/jobs/58_w7_rlseeds.json, unchanged,
through tools/p15_two_lanes.py -> tools/colab_rl.py (hub: inits from the public checkpoint repo, the job's own Track S
task config).

    python tools/p15_w7_kaggle.py --jobs rl-p15-w7-s-B-lr1e-5-rlseed1 rl-p15-w7-s-B-lr1e-5-rlseed2

The kernel is added to runs/kaggle15/plan_w7.json for tools/p15_kaggle_watch.py --plan. Exit 0 when pushed.
"""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "kaggle_harness"))
PLAN = ROOT / "runs/kaggle15/plan_w7.json"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--jobs", nargs=2, required=True, help="one job per lane (two T4s)")
    p.add_argument("--slug", default="cooldown-p15-w7-rlseeds")
    a = p.parse_args(argv)
    defs = {j["name"]: {k: v for k, v in j.items() if k not in ("gpu", "wave")}
            for j in json.loads((ROOT / "configs/phase15/jobs/58_w7_rlseeds.json").read_text())}
    lanes = [[defs[n]] for n in a.jobs]
    from push_job import build_job, push
    folder, kernel_id, item = build_job("first", a.slug, "tools.p15_two_lanes", ["--lanes", json.dumps(lanes)],
                                        pip=["vllm==0.35.0", "transformers==5.25.1"])
    push(folder, item)
    plan = json.loads(PLAN.read_text()) if PLAN.exists() else {"written": "W7 RL seeds on Kaggle (A24)", "kernels": []}
    plan["kernels"].append({"account": "first", "user": item["username"], "slug": a.slug, "lanes": lanes,
                            "jobs": [j for lane in lanes for j in lane]})
    PLAN.parent.mkdir(parents=True, exist_ok=True)
    PLAN.write_text(json.dumps(plan, indent=1) + "\n")
    print(json.dumps({"pushed": kernel_id, "jobs": a.jobs}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
