"""Run one Track N phase on one rented GPU, sequentially, resumably (Stage 0b prompt §4.5).

    python -m train.runpod_chain --phase sweep  --hub_repo <org/name>
    python -m train.runpod_chain --phase stable --seed 0 --peak_lr 2e-3 --hub_repo <org/name>
    python -m train.runpod_chain --phase arms   --seed 0 --peak_lr 2e-3 --hub_repo <org/name>

Each job trains with `train.pretrain` into <runs>/<job> and resumes from that
folder, so a restarted pod continues from its last 15-minute checkpoint. If the
folder is missing (a new pod), the job's own run is pulled from the checkpoint
repo first, then its init_from parent. While a job trains, its folder is pushed
to the repo every --push_minutes (idempotent: only changed files upload), and
once more when it ends, so progress is visible remotely (segment.json, eval.jsonl).
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
PHASES = {
    "sweep": ["configs/stage2/lr_sweep_a.json", "configs/stage2/lr_sweep_b.json"],
    "stable": ["configs/stage2/stable_seed{seed}.json"],
    "arms": ["configs/stage3/arms_seed{seed}.json"],
}


def sweep_run_name(peak_lr, seed=0):
    """The sweep job trained at this LR and seed (names are taken from the sweep specs, not rebuilt)."""
    for spec in PHASES["sweep"]:
        for job in json.loads((ROOT / spec).read_text())["jobs"]:
            if abs(job["config"]["peak_lr"] - peak_lr) < 1e-12 and job["config"]["seed"] == seed:
                return job["name"]
    raise SystemExit(f"No sweep job with peak_lr={peak_lr} seed={seed}")


def load_jobs(phase, seed, peak_lr):
    jobs = []
    for spec in PHASES[phase]:
        for job in json.loads((ROOT / spec.format(seed=seed)).read_text())["jobs"]:
            job = json.loads(json.dumps(job))
            if job["config"].get("peak_lr") == "FROM_SWEEP":
                if peak_lr is None:
                    raise SystemExit(f"{job['name']}: pass --peak_lr (the LR picked by LR_SWEEP_PREREG.md)")
                job["config"]["peak_lr"] = peak_lr
            jobs.append(job)
    return jobs


def ensure_local(name, runs, store):
    """Return <runs>/<name> if it holds a checkpoint, pulling it from the repo when needed; else None."""
    from train.hub_store import pull
    folder = Path(runs) / name
    if not (folder / "ckpt.pt").exists() and store is not None:
        pull(store, name, folder)
    return folder if (folder / "ckpt.pt").exists() else None


def prepare(job, runs, data_dir, store):
    """Config with local data paths, plus --resume_from / --init_from arguments for train.pretrain."""
    cfg = dict(job["config"])
    cfg["data_dir"] = str(Path(data_dir) / "train")
    cfg["eval_dirs"] = {n: str(Path(data_dir) / n) for n in ("val_mix", "val_fwe") if (Path(data_dir) / n).is_dir()}
    own = Path(runs) / job["name"]
    args = []
    if ensure_local(job["name"], runs, store):
        args += ["--resume_from", str(own)]
    elif job.get("resume_from_sweep"):
        # Seed 0: continue the sweep run at the chosen LR (a copy, so the sweep folder stays intact).
        src = ensure_local(sweep_run_name(cfg["peak_lr"], cfg["seed"]), runs, store)
        if src is None:
            raise SystemExit(f"{job['name']}: the seed-0 sweep run for lr={cfg['peak_lr']} is missing")
        shutil.copytree(src, own, ignore=shutil.ignore_patterns("snapshots"))
        args += ["--resume_from", str(own)]
    if job.get("init_from") and "--resume_from" not in args:
        parent = ensure_local(job["init_from"], runs, store)
        if parent is None:
            raise SystemExit(f"{job['name']}: init_from {job['init_from']} is neither local nor in the repo")
        args += ["--init_from", str(parent)]
    return cfg, args


def run_job(job, runs, data_dir, store, max_minutes, ckpt_minutes, push_minutes, max_steps=None, push=None):
    from train.hub_store import push as hub_push
    push = push or hub_push
    cfg, extra = prepare(job, runs, data_dir, store)
    out = Path(runs) / job["name"]
    out.mkdir(parents=True, exist_ok=True)
    (out / "job_config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    cmd = [sys.executable, "-m", "train.pretrain", "--config", str(out / "job_config.json"), "--out", str(out),
           "--max_minutes", str(max_minutes), "--ckpt_minutes", str(ckpt_minutes), *extra]
    if max_steps is not None:
        cmd += ["--max_steps_this_segment", str(max_steps)]
    print(json.dumps({"job": job["name"], "cmd_extra": extra}), flush=True)
    log = (out / "stdout.log").open("a")
    proc = subprocess.Popen(cmd, cwd=ROOT, env={**os.environ, "PYTHONPATH": str(ROOT)}, stdout=log,
                            stderr=subprocess.STDOUT)
    last_push = time.monotonic()
    while proc.poll() is None:
        time.sleep(5)
        if store is not None and (time.monotonic() - last_push) / 60 >= push_minutes:
            push(out, store)
            last_push = time.monotonic()
    log.close()
    if store is not None:
        push(out, store)
    segment = json.loads((out / "segment.json").read_text()) if (out / "segment.json").exists() else None
    return proc.returncode, segment


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--phase", choices=sorted(PHASES), required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--peak_lr", type=float)
    p.add_argument("--hub_repo", help="Checkpoint repo (org/name or file:///dir); omit to keep runs local only")
    p.add_argument("--data_dir", default="/workspace/data/data/N")
    p.add_argument("--runs", default="/workspace/runs")
    p.add_argument("--max_minutes", type=float, default=100000)
    p.add_argument("--ckpt_minutes", type=float, default=15)
    p.add_argument("--push_minutes", type=float, default=15)
    p.add_argument("--max_steps", type=int, help="Smoke: train at most this many steps per job")
    p.add_argument("--only", nargs="*", help="Run only these job names")
    args = p.parse_args()
    from train.hub_store import open_store
    store = open_store(args.hub_repo, private=True) if args.hub_repo else None
    results = {}
    for job in load_jobs(args.phase, args.seed, args.peak_lr):
        if args.only and job["name"] not in args.only:
            continue
        code, segment = run_job(job, args.runs, args.data_dir, store, args.max_minutes, args.ckpt_minutes,
                                args.push_minutes, args.max_steps)
        results[job["name"]] = {"returncode": code, "segment": segment}
        print(json.dumps({"job": job["name"], "returncode": code, "segment": segment}), flush=True)
        if code != 0:
            break
    Path(args.runs).mkdir(parents=True, exist_ok=True)
    (Path(args.runs) / f"chain-{args.phase}-s{args.seed}.json").write_text(json.dumps(results, indent=2) + "\n")
    sys.exit(max([r["returncode"] for r in results.values()] or [0]))


if __name__ == "__main__":
    main()
