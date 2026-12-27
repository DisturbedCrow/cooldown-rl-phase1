"""Wave 2 of Stage 4 (RL_LR_PREREG.md "Then"): the other arms at the wave-1 picks, split over both Kaggle accounts.

    python tools/push_wave2.py --pick_A 1e-5 --pick_B 3e-6 [--push]

Arms, in the push order of the round-2 prompt §5.2 (the arms that span the dose axis first): C, D, E50, E05, B′,
E25, E10, F; seeds 0-2; each at **both** picks (once if equal) → 24 or 48 runs. Jobs are dealt round-robin to the two
accounts in that order, so both accounts start with the dose-spanning arms; inside a kernel `rl/pair_job.py` deals
them to the two T4 lanes. At most ``--per_kernel`` runs per kernel (12 = 6 per lane ≈ 8.5 h, inside the 12-h cap);
more runs make a second kernel per account (part c, d), pushed only after the first one ends (``--part``).
Without --push it prints the plan.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
ORDER = ["C", "D", "E50", "E05", "Bp", "E25", "E10", "F"]
ACCOUNTS = [("first", "vivekgupta008"), ("second", "gvivek008")]
DATASETS = [f"vivekgupta008/cooldown-phase1-n-s{s}-weights" for s in (0, 1, 2)]
PIP = ["vllm==0.35.0", "transformers==5.25.1"]


def lr_tag(lr):
    return f"{lr:.0e}".replace("e-0", "e-")


def jobs(pick_a, pick_b):
    lrs = [pick_a] if pick_a == pick_b else [pick_a, pick_b]
    out = []  # arm-major, both picks inside each arm: whole arms (all seeds, both LRs) finish first
    for arm in ORDER:
        for lr in lrs:
            for seed in (0, 1, 2):
                out.append({"name": f"rl-n-s{seed}-{arm}-lr{lr_tag(lr)}", "init": f"n-s{seed}-{arm}.pt", "lr": lr})
    return out


def plan(pick_a, pick_b, per_kernel=12, colab_lanes=(), per_colab=2):
    """Kaggle kernels for the jobs not given to Colab lanes. Colab lanes take ``per_colab`` jobs each from the END of
    the push order (the arms the prompt ranks last), so the dose-spanning arms run on Kaggle; lanes are disjoint."""
    all_jobs = jobs(pick_a, pick_b)
    n_colab = min(len(all_jobs), per_colab * len(colab_lanes))
    tail = all_jobs[len(all_jobs) - n_colab:] if n_colab else []
    all_jobs = all_jobs[:len(all_jobs) - n_colab]
    colab = {lane: tail[i::len(colab_lanes)] for i, lane in enumerate(colab_lanes)} if colab_lanes else {}
    by_account = {u: all_jobs[i::2] for i, (_, u) in enumerate(ACCOUNTS)}
    kernels = []
    for (acct, user), part_letters in zip(ACCOUNTS, (("a", "c"), ("b", "d"))):
        mine = by_account[user]
        for k, start in enumerate(range(0, len(mine), per_kernel)):
            kernels.append({"account": acct, "user": user, "slug": f"cooldown-phase1-s4-wave2-{part_letters[k]}",
                            "jobs": mine[start:start + per_kernel], "part": k})
    for lane, js in colab.items():
        kernels.append({"account": "colab", "user": "colab", "slug": f"colab-{lane}", "jobs": js, "part": "colab"})
    return kernels


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--pick_A", type=float, required=True)
    p.add_argument("--pick_B", type=float, required=True)
    p.add_argument("--per_kernel", type=int, default=12)
    p.add_argument("--part", type=int, default=0, help="which kernel per account to push (0 first, 1 second)")
    p.add_argument("--colab_lanes", nargs="*", default=[], help="Colab lane names; each takes --per_colab jobs")
    p.add_argument("--per_colab", type=int, default=2)
    p.add_argument("--push", action="store_true")
    args = p.parse_args(argv)
    kernels = plan(args.pick_A, args.pick_B, args.per_kernel, args.colab_lanes, args.per_colab)
    for k in kernels:
        print(json.dumps({"slug": f"{k['user']}/{k['slug']}", "part": k["part"], "n": len(k["jobs"]),
                          "jobs": [j["name"] for j in k["jobs"]]}))
    if not args.push:
        return kernels
    for k in kernels:
        if k["part"] != args.part:  # Colab lanes ("colab") are started from their notebooks, never pushed here
            continue
        job_args = ["--jobs", json.dumps(k["jobs"]), "--task_config", "configs/stage4/task_config_track_n.json",
                    "--backend", "vllm", "--out", "/kaggle/working", "--max_minutes", "650"]
        cmd = [sys.executable, "push_job.py", "--account", k["account"], "--slug", k["slug"], "--job", "rl.pair_job",
               "--job-args", json.dumps(job_args), "--pip", *PIP, "--datasets", *DATASETS, "--push"]
        subprocess.run(cmd, cwd=ROOT / "kaggle_harness", check=True)
    return kernels


if __name__ == "__main__":
    main()
