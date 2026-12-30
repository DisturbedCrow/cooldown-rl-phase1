"""Writes Phase 1.6's queue files (configs/phase16/jobs/*.json) from the designs in configs/phase16/PREREG.md.

    python tools/p16_make_jobs.py [--only p10 p12 ...]

Every job: name, wave (results/phase16/<wave>/<name>/), part (R14), gpu, and either an rl job (train.rl_pod) or a cmd
job (a script run on the VM). The file names fix the R14 order within a part.
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "configs/phase16/jobs"
TC = "configs/stage4/task_config_track_n.json"
X1 = "configs/stage4/task_config_x1.json"
A100_VLLM = "vllm_gpu_memory_utilization=0.08"


def init_of(seed, arm):
    return f"n-s{seed}-{'stable' if arm == 'A' else arm}.pt"


def lr_name(lr):
    return {3e-5: "3e-5", 1e-4: "1e-4", 1e-5: "1e-5"}[lr]


def p10_sft():
    """P1.0: SFT finals with checkpoints kept (re-executions of W2/W2y, new D and A on seeds 3-5)."""
    jobs = []
    kept = {"p15-w2-n-s2-A-lr1e-4"}  # on the Hub already (used as is)
    plan = [(s, a) for s in (0, 1, 2) for a in ("A", "B", "C", "D")] + \
           [(s, a) for s in (4, 5) for a in ("B", "C")] + [(s, a) for s in (3, 4, 5) for a in ("D", "A")]
    for seed, arm in plan:
        for lr in (3e-5, 1e-4):
            if f"p15-w2-n-s{seed}-{arm}-lr{lr_name(lr)}" in kept:
                continue
            name = f"p16-sft-n-s{seed}-{arm}-lr{lr_name(lr)}"
            jobs.append({"name": name, "wave": "sft", "part": 1, "kind": "cmd", "gpu": "A100",
                         "script": "tools/p15_sft_job.py",
                         "args": ["--name", name, "--init", init_of(seed, arm), "--seed", str(seed), "--lr", f"{lr:g}",
                                  "--task_config", TC, "--set", A100_VLLM, "keep_every=0", "keep_checkpoints=1"]})
    return {"10_p10_sft.json": jobs}


SMOKE12 = "rl-p16-smoke-n-s0-A-lr3e-5-k4-negzero"


def p12_offpolicy():
    """P1.2: k = 2, 8 and k = 4 with negative advantages zeroed, A and B at RL LR 3e-5, seeds 0-2."""
    smoke = [{"name": SMOKE12, "wave": "smoke", "part": 1, "init": init_of(0, "A"), "lr": 3e-5, "task_config": TC,
              "gpu": "T4", "args": ["--set", "steps=10", "eval_every=5", "updates_per_batch=4", "advantage_clip_min=0.0",
                                    "sync_check_every=5"]}]
    runs = []
    for variant, sets in (("k2", ["updates_per_batch=2"]), ("k8", ["updates_per_batch=8"]),
                          ("k4-negzero", ["updates_per_batch=4", "advantage_clip_min=0.0"])):
        for seed in (0, 1, 2):
            for arm in ("A", "B"):
                runs.append({"name": f"rl-p16-k-n-s{seed}-{arm}-lr3e-5-{variant}", "wave": "k", "part": 1,
                             "init": init_of(seed, arm), "lr": 3e-5, "task_config": TC, "gpu": None,
                             "args": ["--set", *sets], "post_measure": True, "after": [SMOKE12]})
    return {"20_p12_smoke.json": smoke, "21_p12_k.json": runs}


def theta0_models():
    """(label, spec@seed) of M42 then the extras (PREREG common definitions), in that order."""
    m = []
    for seed in (0, 1, 2):
        for arm in ("A", "B", "Bp", "C", "D", "E05", "E10", "E25", "E50", "F"):
            m.append((f"n-s{seed}-{arm}", f"{init_of(seed, arm)}@{seed}"))
    for seed in (3, 4, 5):
        for arm in ("A", "B", "C", "D"):
            m.append((f"n-s{seed}-{arm}", f"{init_of(seed, arm)}@{seed}"))
    for seed in (3, 4, 5):
        for arm in ("E05", "E10", "E25", "E50"):
            m.append((f"n-s{seed}-{arm}", f"hub:n-s{seed}-{arm}@{seed}"))
    for arm, run in (("A", "s15-stable"), ("B", "s15-B"), ("C", "s15-C"), ("D", "s15-D")):
        m.append((f"s-{arm}", f"hub:{run}@0"))
    return m


SMOKE11 = "p16-curv-smoke"


def p11_curv(n_jobs=10):
    """P1.1 theta0 curvature: a GPU smoke (one Track N, one Track S model, tiny probe counts), then the models."""
    models = theta0_models()
    smoke = [{"name": SMOKE11, "wave": "curv", "part": 1, "kind": "cmd", "gpu": "A100", "script": "tools/p16_curv.py",
              "args": ["theta0", "--models", "n-s0-B=n-s0-B.pt@0", "s-B=hub:s15-B@0", "--min_probes", "4",
                       "--max_probes", "6"]}]
    jobs = []
    for i in range(n_jobs):
        part = models[i::n_jobs]
        jobs.append({"name": f"p16-curv-theta0-{i:02d}", "wave": "curv", "part": 1, "kind": "cmd", "gpu": "A100",
                     "group": "curv", "group_max": 3, "after": [SMOKE11], "script": "tools/p16_curv.py",
                     "args": ["theta0", "--models", *[f"{lab}={spec}" for lab, spec in part]]})
    return {"05_p11_curv.json": smoke + jobs}


MAKERS = {"p10": p10_sft, "p11": p11_curv, "p12": p12_offpolicy}


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--only", nargs="*")
    args = p.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    for key, fn in MAKERS.items():
        if args.only and key not in args.only:
            continue
        for fname, jobs in fn().items():
            (OUT / fname).write_text(json.dumps(jobs, indent=1) + "\n")
            print(fname, len(jobs))


if __name__ == "__main__":
    main()
