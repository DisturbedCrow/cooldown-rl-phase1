"""Write Phase 1.5 queue files whose contents depend on a decision rule's outcome (configs/phase15/jobs/).

    python tools/p15_make_jobs.py w3c --lr A=3e-5 C=3e-5 D=3e-5        # W3c A, C, D (B is 30_w3c_B.json)
    python tools/p15_make_jobs.py w5 --lr A=3e-5 B=1e-5                 # W5 updates_per_batch k = 2, 4, 8
    python tools/p15_make_jobs.py w4rl --config configs/phase15/task_config_ood.json --lr A=3e-5 B=1e-5 C=3e-5

Every LR comes from a logged rule application (decisions.jsonl); this script only spells out the job dicts so no
queue file is written by hand. W3c and W4 RL runs go straight to 1,500 steps, keep every 300-step checkpoint with
its optimizer state and are never pruned (PREREG A4); W5 runs are 300 batches.
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
JOBS = ROOT / "configs/phase15/jobs"
TC_N = "configs/stage4/task_config_track_n.json"
TC_X1 = "configs/stage4/task_config_x1.json"


def lr_tag(lr):
    return f"{lr:.0e}".replace("e-0", "e-")


def init_of(arm, seed):
    return f"n-s{seed}-stable.pt" if arm == "A" else f"n-s{seed}-{arm}.pt"


def rl_job(name, wave, arm, seed, lr, tc, extra_set=(), long=True, gpu="T4"):
    sets = ["steps=1500", "keep_every=300"] if long else []
    sets += list(extra_set)
    job = {"name": name, "wave": wave, "init": init_of(arm, seed), "lr": lr, "task_config": tc, "gpu": gpu}
    if sets:
        job["args"] = ["--set", *sets]
    if long:
        job["keep_state"] = True
    return job


def w3c(lrs):
    """PREREG A9: Set 1 only (main tasks); B is 30_w3c_B.json; the arms given in --lr (A, C)."""
    jobs = []
    for tag, tc, arms in (("", TC_N, tuple(a for a in ("A", "C") if a in lrs)),):
        for arm in arms:
            for s in (0, 1, 2):
                lr = lrs[arm]
                jobs.append(rl_job(f"rl-p15-w3c-{tag}n-s{s}-{arm}-lr{lr_tag(lr)}", "w3c", arm, s, lr, tc))
    return jobs


def w5(lrs):
    """PREREG A9.5: k = 4 only."""
    return [rl_job(f"rl-p15-w5-n-s{s}-{arm}-lr{lr_tag(lrs[arm])}-k{k}", "w5", arm, s, lrs[arm], TC_N,
                   extra_set=[f"updates_per_batch={k}"], long=False)
            for k in (4,) for arm in ("A", "B") for s in (0, 1, 2)]


def w4rl(lrs, config):
    return [rl_job(f"rl-p15-w4-ood-n-s{s}-{arm}-lr{lr_tag(lrs[arm])}", "w4", arm, s, lrs[arm], config)
            for arm in ("A", "C", "B") for s in (0, 1, 2)]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("what", choices=("w3c", "w5", "w4rl"))
    p.add_argument("--lr", nargs="+", required=True, metavar="ARM=LR")
    p.add_argument("--config")
    p.add_argument("--dry_run", action="store_true")
    args = p.parse_args(argv)
    lrs = {k: float(v) for k, v in (x.split("=", 1) for x in args.lr)}
    jobs, name = {"w3c": (lambda: (w3c(lrs), f"31_w3c_{''.join(sorted(lrs))}.json")), "w5": (lambda: (w5(lrs), "40_w5.json")),
                  "w4rl": (lambda: (w4rl(lrs, args.config), "35_w4_rl.json"))}[args.what]()
    if args.dry_run:
        print(json.dumps([j["name"] for j in jobs], indent=1))
        return jobs
    (JOBS / name).write_text(json.dumps(jobs, indent=1) + "\n")
    print(f"wrote {JOBS / name}: {len(jobs)} jobs")
    return jobs


if __name__ == "__main__":
    main()
