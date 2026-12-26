"""Run up to two training jobs in one Kaggle session, one per T4 (brief §2).

The spec file (committed under configs/) lists jobs:

    {"jobs": [{"name": "n-s0-lr1e-3", "track": "N", "config": {...},
               "init_from": "n-s0-stable"}, ...],
     "max_minutes": 660, "ckpt_minutes": 15}

For each job, inputs are found by name under the input root, so the same spec
works for every segment of a chain:

* data: the ``data/<track>`` folder of an attached Stage 1 kernel; ``train/``
  is the stream and ``val_mix``/``val_fwe`` are the eval sets;
* resume: any attached folder named after the job (a previous segment);
* init: any attached folder named after ``init_from`` (the stable checkpoint).

Each job writes to ``<out>/<name>/`` and logs to ``<out>/<name>/stdout.log``.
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


def find_dirs(root, name):
    return sorted(str(p) for p in Path(root).rglob(name) if p.is_dir())


def stage(data_dir, stage_root):
    """Copy one data/<track> folder to local disk once per session; return the local copy.

    Kaggle's /kaggle/input mount made the random-offset reads of the training
    stream the bottleneck (about 7.5k vs 16.5k tok/s in the Stage 2 smoke). The
    local copy is byte-identical, so data_id (from the copied manifest) is unchanged.
    """
    src, dst = Path(data_dir), Path(stage_root) / Path(data_dir).name
    want = {p.relative_to(src): p.stat().st_size for p in src.rglob("*") if p.is_file()}
    have = {p.relative_to(dst): p.stat().st_size for p in dst.rglob("*") if p.is_file()} if dst.exists() else {}
    if have != want:
        tmp = dst.with_name(dst.name + ".tmp")
        shutil.rmtree(tmp, ignore_errors=True)
        shutil.copytree(src, tmp)
        shutil.rmtree(dst, ignore_errors=True)
        os.replace(tmp, dst)
    return str(dst)


def from_hub(name, hub_repo, hub_cache):
    """Pull runs/<name>/ from the checkpoint repo into hub_cache/<name> once; [] when absent there."""
    from train.hub_store import open_store, pull
    local = Path(hub_cache) / name
    if not list(local.glob("ckpt.pt")):
        pull(open_store(hub_repo), name, local)
    return [str(local)] if list(local.glob("ckpt.pt")) else []


def resolve(job, input_root, stage_root=None, hub_repo=None, hub_cache=None):
    data = [d for d in find_dirs(input_root, job["track"]) if Path(d, "train").is_dir() and Path(d).parent.name == "data"]
    if job.get("track") and not data:
        raise SystemExit(f"No data/{job['track']} folder under {input_root}")
    if data and stage_root:
        data = [stage(data[0], stage_root)]
    cfg = dict(job["config"])
    if data:
        cfg["data_dir"] = str(Path(data[0]) / "train")
        cfg["eval_dirs"] = {n: str(Path(data[0]) / n) for n in ("val_mix", "val_fwe") if Path(data[0], n).is_dir()}
    resume = [d for d in find_dirs(input_root, job["name"]) if list(Path(d).glob("ckpt.pt"))]
    if not resume and hub_repo:
        resume = from_hub(job["name"], hub_repo, hub_cache)  # a killed pod's last pushed segment
    init = [d for d in find_dirs(input_root, job["init_from"]) if list(Path(d).glob("ckpt.pt"))] \
        if job.get("init_from") else []
    if job.get("init_from") and not init and not resume and hub_repo:
        init = from_hub(job["init_from"], hub_repo, hub_cache)
    if job.get("init_from") and not init and not resume:
        raise SystemExit(f"{job['name']}: init_from {job['init_from']} is not attached")
    return cfg, resume, init


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--spec", required=True)
    p.add_argument("--input_root", default="/kaggle/input")
    p.add_argument("--out", default="/kaggle/working")
    p.add_argument("--stage_root", default="/kaggle/temp/data",
                   help="Copy the data to this local folder first; empty string reads from the input mount")
    p.add_argument("--smoke", action="store_true", help="Each job trains 10 steps, ckpt every step")
    p.add_argument("--hub_repo", help="Checkpoint repo (org/name, or file:///dir) to pull missing parents from")
    p.add_argument("--hub_cache", default="/kaggle/temp/hub", help="Where pulled runs are stored")
    args = p.parse_args()
    spec = json.loads((ROOT / args.spec).read_text())
    jobs = spec["jobs"]
    if not 1 <= len(jobs) <= 2 or len({j["name"] for j in jobs}) != len(jobs):
        raise SystemExit("A spec runs one or two uniquely named jobs")
    procs = []
    for gpu, job in enumerate(jobs):
        started = time.monotonic()
        cfg, resume, init = resolve(job, args.input_root, args.stage_root or None, args.hub_repo, args.hub_cache)
        print(json.dumps({"job": job["name"], "data_dir": cfg.get("data_dir"),
                          "resolve_seconds": round(time.monotonic() - started, 1)}), flush=True)
        out = Path(args.out) / job["name"]
        out.mkdir(parents=True, exist_ok=True)
        (out / "job_config.json").write_text(json.dumps(cfg, indent=2) + "\n")
        cmd = [sys.executable, "-m", "train.pretrain", "--config", str(out / "job_config.json"), "--out", str(out),
               "--max_minutes", str(spec.get("max_minutes", 660)), "--ckpt_minutes", str(spec.get("ckpt_minutes", 15))]
        if resume:
            cmd += ["--resume_from", *resume]
        if init:
            cmd += ["--init_from", *init]
        if args.smoke:
            cmd += ["--max_steps_this_segment", "10", "--ckpt_minutes", "0"]
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu), "PYTHONPATH": str(ROOT)}
        log = (out / "stdout.log").open("a")
        print(json.dumps({"job": job["name"], "gpu": gpu, "resume": resume, "init": init}), flush=True)
        procs.append((job["name"], subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT), log))
    codes = {}
    while procs:
        for item in list(procs):
            name, proc, log = item
            if proc.poll() is not None:
                codes[name] = proc.returncode
                log.close()
                procs.remove(item)
                print(json.dumps({"job": name, "returncode": proc.returncode}), flush=True)
        time.sleep(5)
    summary = {name: json.loads((Path(args.out) / name / "segment.json").read_text())
               if (Path(args.out) / name / "segment.json").exists() else None for name in codes}
    (Path(args.out) / "pair.json").write_text(json.dumps({"returncodes": codes, "segments": summary}, indent=2) + "\n")
    for name in codes:
        tail = (Path(args.out) / name / "stdout.log").read_text()[-3000:]
        print(f"--- {name} (exit {codes[name]})\n{tail}", flush=True)
    sys.exit(max(codes.values()))


if __name__ == "__main__":
    main()
