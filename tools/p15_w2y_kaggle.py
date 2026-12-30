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
    global PLAN
    from push_job import build_job, push
    if "--lanes" in sys.argv:  # generic: --lanes <job file> <slug> <name,name|name,name>  (SFT jobs, W2's lane format)
        i = sys.argv.index("--lanes")
        jobfile, slug, spec = sys.argv[i + 1], sys.argv[i + 2], sys.argv[i + 3]
        PLAN = ROOT / f"runs/kaggle15/plan_{slug}.json"
        jobs = {j["name"]: j for j in json.loads((ROOT / jobfile).read_text())}
        lanes = [[lane_job(jobs[n]) for n in lane.split(",")] for lane in spec.split("|")]
    elif "--a27k" in sys.argv:  # A27 tail on the free Kaggle slot: each lane waits for its branch on the Hub
        PLAN = ROOT / "runs/kaggle15/plan_a27k.json"
        jobs = {j["name"]: {**{k: v for k, v in j.items() if k not in ("gpu", "wave")}, "wait_hub_minutes": 300}
                for j in json.loads((ROOT / "configs/phase15/jobs/61_w6e_rl.json").read_text())}
        lanes = [[jobs["rl-p15-w6-n-s4-E25-lr3e-5"], jobs["rl-p15-w6-n-s4-E50-lr3e-5"]],
                 [jobs["rl-p15-w6-n-s3-E25-lr1e-5"], jobs["rl-p15-w6-n-s3-E50-lr1e-5"]]]
        slug = "cooldown-p15-w6e-tail"
    elif "--a31" in sys.argv:  # A31: RL B@3e-5 k = 4, seeds 0 and 1 (one per GPU); seed 2 runs on Colab
        PLAN = ROOT / "runs/kaggle15/plan_w5b.json"
        jobs = {j["name"]: {k: v for k, v in j.items() if k not in ("gpu", "wave")}
                for j in json.loads((ROOT / "configs/phase15/jobs/66_a31_w5b.json").read_text())}
        lanes = [[jobs["rl-p15-w5-n-s0-B-lr3e-5-k4"]], [jobs["rl-p15-w5-n-s1-B-lr3e-5-k4"]]]
        slug = "cooldown-p15-w5b-k4"
    elif "--a29" in sys.argv:  # A29.3: SFT B, C at 2e-4 on seeds 0-2 (a second T4 x 2 kernel)
        PLAN = ROOT / "runs/kaggle15/plan_w2x2.json"
        jobs = {j["name"]: j for j in json.loads((ROOT / "configs/phase15/jobs/64_a29_extra.json").read_text())}
        names = [f"p15-w2x-n-s{s}-{a}-lr2e-4" for s in (0, 1, 2) for a in ("B", "C")]
        lanes = [[lane_job(jobs[n]) for n in names[:3]], [lane_job(jobs[n]) for n in names[3:]]]
        slug = "cooldown-p15-w2x-sft-2e-4"
    else:
        jobs = {j["name"]: j for j in json.loads((ROOT / "configs/phase15/jobs/60a_w2y_sft.json").read_text())}
        lanes = [[lane_job(jobs[f"p15-w2y-n-s{s}-{arm}-lr{lr}"]) for lr in ("1e-4", "3e-4", "3e-5") for arm in ("B", "C")]
                 for s in (4, 5)]
        slug = "cooldown-p15-w2y-sft"
    folder, kernel_id, item = build_job("first", slug, "tools.p15_two_lanes", ["--lanes", json.dumps(lanes)],
                                        pip=["vllm==0.35.0", "transformers==5.25.1"])
    push(folder, item)
    plan = {"written": f"Phase 1.5 SFT on Kaggle ({slug})", "kernels": [
        {"account": "first", "user": item["username"], "slug": slug, "lanes": lanes,
         "jobs": [j for lane in lanes for j in lane]}]}
    PLAN.parent.mkdir(parents=True, exist_ok=True)
    PLAN.write_text(json.dumps(plan, indent=1) + "\n")
    print(json.dumps({"pushed": kernel_id, "jobs": [j["name"] for lane in lanes for j in lane]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
