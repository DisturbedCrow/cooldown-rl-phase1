"""A28.1 SFT runs of seeds 4 and 5 on the one Kaggle account (the human, 2026-12-30: "use all available gpus - azure,
kaggle and collab"): one T4 x 2 kernel, lane 0 = seed 4, lane 1 = seed 5.

    python tools/p15_w2y_kaggle.py

The jobs are those of configs/phase15/jobs/60a_w2y_sft.json, in W2's Kaggle lane format (tools/colab_rl.py kind "sft":
the same sft.sft command and settings as tools/p15_sft_job.py; drop_checkpoints, as W2's Kaggle lanes, A15). The
kernel is added to runs/kaggle15/plan_w2y.json for tools/p15_kaggle_watch.py --plan (collects the results when the
kernel ends; releases what it did not finish to the Azure queue; deletes it if still queued at --release_at).
"""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "kaggle_harness"))
PLAN = ROOT / "runs/kaggle15/plan_w2y.json"


def lane_job(j):
    a = j["args"]
    val = lambda k: a[a.index(k) + 1]
    sets = a[a.index("--set") + 1:]
    return {"name": j["name"], "kind": "sft", "init": val("--init"), "lr": float(val("--lr")),
            "task_config": val("--task_config"), "set": sets, "drop_checkpoints": True}


def main():
    from push_job import build_job, push
    jobs = {j["name"]: j for j in json.loads((ROOT / "configs/phase15/jobs/60a_w2y_sft.json").read_text())}
    lanes = [[lane_job(jobs[f"p15-w2y-n-s{s}-{arm}-lr{lr}"]) for lr in ("1e-4", "3e-4", "3e-5") for arm in ("B", "C")]
             for s in (4, 5)]
    slug = "cooldown-p15-w2y-sft"
    folder, kernel_id, item = build_job("first", slug, "tools.p15_two_lanes", ["--lanes", json.dumps(lanes)],
                                        pip=["vllm==0.35.0", "transformers==5.25.1"])
    push(folder, item)
    plan = {"written": "A28.1 SFT seeds 4-5 on Kaggle", "kernels": [
        {"account": "first", "user": item["username"], "slug": slug, "lanes": lanes,
         "jobs": [j for lane in lanes for j in lane]}]}
    PLAN.parent.mkdir(parents=True, exist_ok=True)
    PLAN.write_text(json.dumps(plan, indent=1) + "\n")
    print(json.dumps({"pushed": kernel_id, "jobs": [j["name"] for lane in lanes for j in lane]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
