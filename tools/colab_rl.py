"""Stage 4 GRPO runs on a free Colab T4, one after another, with no credentials (an extra lane beside Kaggle).

    python tools/colab_rl.py --jobs '[{"name": "rl-n-s0-C-lr1e-5", "init": "n-s0-C.pt", "lr": 1e-05}, ...]' \
        [--task_config configs/stage4/task_config_track_n.json] [--max_minutes 700]

Each run is exactly the command rl/pair_job.py gives a Kaggle lane (rl.pair_job.command: rl.grpo --init <weights>
--task-config <config> --lr <lr> --backend vllm --out <dir> --max_minutes <left>), so a Colab run and a Kaggle run of
the same job are the same recipe and the same seeds. Weights come anonymously from the public Kaggle datasets
(tools/colab_prerl.py). Before starting a job it asks GitHub master whether results/stage4/<wave>/<name>/segment.json
exists (any lane may have finished it) and skips it if so. It also skips a job already finished in its own --work folder
(a restarted Azure lane after a Spot eviction: a finished run is pruned to its final weights, so rl.grpo would find no
checkpoint and retrain it from step 0); an unfinished one resumes from its newest checkpoint as before.

When a run ends, one line ``@@RESULT rl-<name> <base64 of gzip(json)>`` carries config.json, segment.json, eval.jsonl,
steps.jsonl and rollouts.jsonl (all the small files; the weights stay on Colab and are lost with the runtime, which
the record says), the return code, seconds and the log tail. tools/colab_collect.py writes them to
results/stage4/colab/<name>/. A run cut by a disconnect is lost (it restarts from step 0 elsewhere).
"""
import argparse
import base64
import gzip
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
RAW = "https://raw.githubusercontent.com/DisturbedCrow/cooldown-rl-phase1/master/results/stage4"
FILES = ("config.json", "segment.json", "eval.jsonl", "steps.jsonl", "rollouts.jsonl")


RAW15 = "https://raw.githubusercontent.com/DisturbedCrow/cooldown-rl-phase1/master/results/phase15"


def done_elsewhere(name, folders=("sweep", "wave2", "colab", "x1", "kl", "azure")):
    if name.startswith(("rl-p15-", "p15-")):  # Phase 1.5: done by another lane (RL: segment.json; SFT job: DONE)
        try:
            path = (f"{name.split('-')[2]}/{name}/segment.json" if name.startswith("rl-") else
                    f"{name.split('-')[1]}/{name}/DONE")
            req = urllib.request.Request(f"{RAW15}/{path}", method="HEAD")
            with urllib.request.urlopen(req, timeout=30) as r:
                if r.status == 200:
                    return "phase15"
        except Exception:
            pass
        return None
    for folder in folders:
        try:
            req = urllib.request.Request(f"{RAW}/{folder}/{name}/segment.json", method="HEAD")
            with urllib.request.urlopen(req, timeout=30) as r:
                if r.status == 200:
                    return folder
        except Exception:
            continue
    return None


HUB = "vivek008g/cooldown-rl-phase1-ckpts"  # public since 2026-12-29: data/N/val_fwe without credentials
VAL_FWE_SHA = "a24a08f8a429cce54165c60c4f170da413c43b3643aa96560e158b2e93b6a138"


def post_measure(run, init, work):
    """Phase 1.5 (W5 on Colab): W1's paired losses on [pre = init, post = the run's final checkpoint] -> run/loss.json.

    Same settings as tools/p15_w1.py: val_mix, val_fwe, tasks; 32 x 16 x 1,024 tokens, seed 4242; 512 task examples."""
    import hashlib
    from huggingface_hub import hf_hub_download
    from tools import colab_prerl as fetch
    fetch.WORK = Path(work)
    valmix = fetch.valmix()
    fwe = Path(work) / "data/N/val_fwe"
    fwe.mkdir(parents=True, exist_ok=True)
    src = Path(hf_hub_download(HUB, "data/N/val_fwe/fineweb_edu_000.bin"))
    if hashlib.sha256(src.read_bytes()).hexdigest() != VAL_FWE_SHA:
        raise SystemExit("val_fwe shard does not match the Stage 1 manifest")
    (fwe / src.name).write_bytes(src.read_bytes())
    final = sorted((Path(run) / "checkpoints").glob("step_*"))[-1]
    cmd = [sys.executable, "-m", "analysis.measure.run", "--models", f"pre={init}", f"post={final}", "--measures", "loss",
           "--loss_sets", "val_mix", "val_fwe", "tasks", "--eval_dir", str(valmix), "--fwe_dir", str(fwe),
           "--batches", "32", "--batch_size", "16", "--seq", "1024", "--task_examples", "512", "--micro_batch", "4",
           "--out", str(Path(run) / "loss.json")]
    with (Path(run) / "loss.log").open("w") as fh:
        return subprocess.run(cmd, cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT,
                              env={**os.environ, "PYTHONPATH": str(ROOT)}).returncode


def val_fwe_dir(work):
    import hashlib
    from huggingface_hub import hf_hub_download
    fwe = Path(work) / "data/N/val_fwe"
    fwe.mkdir(parents=True, exist_ok=True)
    src = Path(hf_hub_download(HUB, "data/N/val_fwe/fineweb_edu_000.bin"))
    if hashlib.sha256(src.read_bytes()).hexdigest() != VAL_FWE_SHA:
        raise SystemExit("val_fwe shard does not match the Stage 1 manifest")
    (fwe / src.name).write_bytes(src.read_bytes())
    return fwe


def hub_weights(run, work):
    """runs/<run>/ckpt.pt of the public checkpoint repo (e.g. W7's s15-B), as Phase 1's Track S RL used it; a merge
    run (s15-D: model.safetensors, no ckpt.pt) comes as its folder, as Phase 1's Dx run was given."""
    import shutil
    from huggingface_hub import hf_hub_download, snapshot_download
    from huggingface_hub.errors import EntryNotFoundError
    folder = Path(work) / "weights" / run
    dest = folder / "ckpt.pt"
    if dest.exists() or (folder / "model.safetensors").exists():
        return dest if dest.exists() else folder
    folder.mkdir(parents=True, exist_ok=True)
    try:
        shutil.copyfile(hf_hub_download(HUB, f"runs/{run}/ckpt.pt"), dest)
        return dest
    except EntryNotFoundError:
        got = Path(snapshot_download(HUB, allow_patterns=[f"runs/{run}/*"], ignore_patterns=[f"runs/{run}/snapshots/*"]))
        for f in (got / "runs" / run).iterdir():
            if f.is_file():
                shutil.copyfile(f, folder / f.name)
        return folder


def wait_for_hub(run, minutes, poll=120):
    """PREREG A27 lanes started before their branch ends: True once runs/<run>/segment.json on the public checkpoint
    repo says finished (pushed in one commit with its ckpt.pt), False after ``minutes``."""
    from huggingface_hub import hf_hub_download
    deadline = time.monotonic() + minutes * 60
    while True:
        try:
            seg = json.loads(Path(hf_hub_download(HUB, f"runs/{run}/segment.json", force_download=True)).read_text())
            if seg.get("finished"):
                return True
        except Exception:  # not pushed yet
            pass
        if time.monotonic() > deadline:
            return False
        print(f"@@WAIT {run} not finished on the Hub yet", flush=True)
        time.sleep(poll)


def init_seed(job):
    """Pretraining seed of a Track N init, from its file name n-s<k>-<arm>.pt (a job name like p15-w4-sft-n-s0-B has
    other "-s" pieces)."""
    import re
    return int(re.match(r"n-s(\d+)-", Path(job["init"]).name).group(1))


def sft_command(job, weights, out, work, minutes):
    """The exact sft.sft call of tools/p15_sft_job.py (same recipe), with data fetched without credentials."""
    from tools import colab_prerl as fetch
    fetch.WORK = Path(work)
    valmix = fetch.valmix()
    return [sys.executable, "-m", "sft.sft", "--init", str(weights), "--task-config", str(ROOT / job["task_config"]),
            "--lr", str(job["lr"]), "--backend", "vllm", "--out", str(Path(out) / job["name"]), "--max_minutes",
            str(minutes), "--set", f"val_mix_dir={valmix}", f"val_fwe_dir={val_fwe_dir(work)}", *job.get("set", [])]


def pack(out, name, code, secs, log):
    run = out / name
    payload = {"kind": "rl", "name": name, "returncode": code, "seconds": secs,
               "log_tail": log.read_text()[-3000:] if log.exists() else ""}
    if (run / "loss.json").exists():
        payload["loss.json"] = (run / "loss.json").read_text()
    for f in FILES:
        p = run / f
        if p.exists():
            payload[f] = p.read_text()
    return payload


def emit(name, payload):
    blob = base64.b64encode(gzip.compress(json.dumps(payload).encode(), 9)).decode()
    print(f"@@RESULT rl-{name} {blob}", flush=True)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", required=True, help="JSON list of {name, init, lr[, args]} (rl/pair_job.py's format)")
    p.add_argument("--task_config", default="configs/stage4/task_config_track_n.json")
    p.add_argument("--max_minutes", type=float, default=700, help="session budget, from start")
    p.add_argument("--min_start_minutes", type=float, default=20)
    p.add_argument("--work", default=os.environ.get("PRERL_WORK", "/content/prerl"))
    p.add_argument("--no_remote_check", action="store_true")
    args = p.parse_args(argv)
    from rl import pair_job
    from tools import colab_prerl as fetch
    fetch.WORK = Path(args.work)
    out = Path(args.work) / "rl"
    out.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    codes = {}
    for job in json.loads(args.jobs):
        name = job["name"]
        local = out / name / "segment.json"
        try:  # an empty or cut segment.json (a power cut) means "not known finished": rl.grpo resumes and rewrites it
            local_done = local.exists() and json.loads(local.read_text()).get("finished")
        except json.JSONDecodeError:
            local_done = False
        if local_done:
            print(f"@@SKIP {name} done here: {local}", flush=True)
            continue
        where = None if args.no_remote_check else done_elsewhere(name)
        if where:
            print(f"@@SKIP {name} done: results/stage4/{where}/{name}", flush=True)
            continue
        left = args.max_minutes - (time.monotonic() - started) / 60
        if left < args.min_start_minutes:
            print(f"@@SKIP {name} only {left:.0f} min left", flush=True)
            continue
        if Path(job["init"]).exists():  # a local checkpoint (Track S RL on the A100: /workspace/runs/<run>/...)
            weights = Path(job["init"])
        elif job["init"].startswith("hub:"):  # Phase 1.5 W7: a run's final ckpt.pt from the public checkpoint repo
            if job.get("wait_hub_minutes") and not wait_for_hub(job["init"][4:], job["wait_hub_minutes"]):
                print(f"@@SKIP {name} its init {job['init']} is not finished on the Hub after "
                      f"{job['wait_hub_minutes']} min", flush=True)
                continue
            weights = hub_weights(job["init"][4:], args.work)
        else:
            weights = fetch.weights(init_seed(job), job["init"])
        if job.get("kind") == "sft":  # Phase 1.5 W2/W4/W7 SFT on a free lane: sft.sft with W2's loss-set data
            cmd = sft_command(job, weights, out, args.work, round(left - 6, 1))
        else:
            task_config = ROOT / job.get("task_config", args.task_config)  # a job's own config wins (W7: Track S)
            cmd = pair_job.command({**job, "init": str(weights)}, task_config, "vllm", out, round(left - 6, 1))
        log = out / f"{name}.log"
        t = time.time()
        print(json.dumps({"job": name, "cmd": cmd[1:]}), flush=True)
        with log.open("w") as fh:
            code = subprocess.run(cmd, cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT,
                                  env={**os.environ, "PYTHONPATH": str(ROOT)}).returncode
        codes[name] = code
        if code == 0 and job.get("post_measure"):
            print(json.dumps({"job": name, "post_measure_rc": post_measure(out / name, weights, args.work)}), flush=True)
        emit(name, pack(out, name, code, time.time() - t, log))
        if job.get("drop_checkpoints"):  # a lane with a small disk (Kaggle): the logged curves are the result
            import shutil
            for sub in ("checkpoints", "init_hf"):
                shutil.rmtree(out / name / sub, ignore_errors=True)
        print(f"@@DONE {name} rc={code} {time.time() - t:.0f}s", flush=True)
    print("@@ALL", json.dumps(codes), flush=True)


if __name__ == "__main__":
    main()
