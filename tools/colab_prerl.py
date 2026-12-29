"""Pre-RL work on a free Colab T4, one model at a time, with no credentials (Stage 3/4 extras).

    python tools/colab_prerl.py passk   --models s0:C s0:D ...   # pre-RL pass@k on the frozen tasks (vLLM)
    python tools/colab_prerl.py measure --models s1:C s0:Bp ...  # the Stage 3 measurements that the pods' cap skipped

Weights come from the public Kaggle datasets vivekgupta008/cooldown-phase1-n-s<k>-weights and the val_mix shards from
the public dataset vivekgupta008/cooldown-phase1-n-valmix (byte-identical to the data notebook's version 1; sha256
checked against its manifest), downloaded anonymously. Each model's result is printed as one line
``@@RESULT <name> <base64 of gzip(json)>`` as soon as it is done, so a Colab disconnect loses at most the model in
progress; the notebook output is read back and decoded by tools/colab_collect.py.

passk   = ``rl.calibrate`` report mode on the frozen config configs/stage4/task_config_track_n.json: the 512 GRPO eval
          problems, 64 samples each at T = 1.0, unbiased pass@k for k in 1..64, plus greedy (spec §6.1).
measure = ``analysis.measure.run`` with the pods' settings (8 val_mix batches × 16, val seed 4242, 20 probes, 20 power
          iterations, σ ∈ {1e-3, 3e-3, 1e-2} × 20 draws with both density conditions (D1 amendment: loss and task
          pass@1 on 64 problems), 2,000 entropy examples), except: one model per call, no
          interpolation (it needs model pairs), spectra kept as per-matrix summaries only (--no_spectra_values), and
          on a 15 GB T4 the notebook passes `-- --micro_batch 2` (rows per forward/HVP piece: memory only; the pods
          used 4 and peaked at 18.6 GB, which is out of memory on a T4).
"""
import argparse
import base64
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
API = "https://www.kaggle.com/api/v1/datasets/download/vivekgupta008"
WORK = Path(__import__("os").environ.get("PRERL_WORK", "/content/prerl"))
TASK_CONFIG = ROOT / "configs/stage4/task_config_track_n.json"


def parse(model):
    """seed:arm, e.g. s0:C (weights from the seed's public Kaggle dataset); seed:arm@hub takes the run's final ckpt.pt
    from the public checkpoint repo instead (PREREG A27: W6's E arms of seeds 3-5 have no Kaggle export)."""
    spec, _, source = model.partition("@")
    seed, arm = spec.split(":")
    seed = int(seed.lstrip("s"))
    file = f"n-s{seed}-stable.pt" if arm == "A" else f"n-s{seed}-{arm}.pt"
    return seed, arm, (f"hub:n-s{seed}-{'stable' if arm == 'A' else arm}" if source == "hub" else file)


def fetch(url, dest, tries=4):
    dest.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(tries):
        try:
            tmp = dest.with_suffix(dest.suffix + ".part")
            with urllib.request.urlopen(url, timeout=120) as r, tmp.open("wb") as f:
                while True:
                    chunk = r.read(1 << 22)
                    if not chunk:
                        break
                    f.write(chunk)
            tmp.rename(dest)
            return dest
        except Exception as exc:  # network hiccup: retry
            print(f"download retry {attempt + 1}: {exc}", flush=True)
            time.sleep(10 * (attempt + 1))
    raise SystemExit(f"could not download {url}")


def weights(seed, file):
    if file.startswith("hub:"):
        from colab_rl import hub_weights  # tools/ is this script's folder
        return hub_weights(file[4:], WORK)
    dest = WORK / "weights" / file
    if not dest.exists():
        fetch(f"{API}/cooldown-phase1-n-s{seed}-weights/{file}", dest)
    return dest


def valmix():
    root = WORK / "data/N"
    manifest = root / "manifest.json"
    if not manifest.exists():
        fetch(f"{API}/cooldown-phase1-n-valmix/manifest.json", manifest)
    for f in json.loads(manifest.read_text())["files"]:
        if "/val_mix/" not in f["file"]:
            continue
        rel = f["file"][2:]  # strip "N/"
        dest = root / rel
        if not dest.exists():
            fetch(f"{API}/cooldown-phase1-n-valmix/{rel.replace('/', '%2F')}", dest)
        if hashlib.sha256(dest.read_bytes()).hexdigest() != f["sha256"]:
            raise SystemExit(f"{rel}: sha256 does not match the manifest")
    return root / "val_mix"


def emit(name, payload):
    blob = base64.b64encode(gzip.compress(json.dumps(payload).encode(), 9)).decode()
    print(f"@@RESULT {name} {blob}", flush=True)


def run(cmd, log):
    t = time.time()
    with log.open("w") as fh:
        code = subprocess.run(cmd, cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT,
                              env={**__import__("os").environ, "PYTHONPATH": str(ROOT), "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}).returncode
    return code, time.time() - t


def passk(model, extra, task_config=TASK_CONFIG, tag=""):
    seed, arm, file = parse(model)
    out = WORK / f"passk{tag}" / f"n-s{seed}-{arm}"
    cmd = [sys.executable, "-m", "rl.calibrate", "--model", str(weights(seed, file)), "--backend", "vllm",
           "--task-config", str(task_config), "--out", str(out), *extra]
    code, secs = run(cmd, WORK / f"passk{tag}-n-s{seed}-{arm}.log")
    payload = {"kind": "passk", "seed": seed, "arm": arm, "returncode": code, "seconds": secs, "cmd": cmd[1:],
               "task_config": str(Path(task_config).relative_to(ROOT)) if Path(task_config).is_relative_to(ROOT)
               else str(task_config),
               "log_tail": (WORK / f"passk{tag}-n-s{seed}-{arm}.log").read_text()[-3000:]}
    if code == 0:
        payload["calibration"] = json.loads((out / "calibration.json").read_text())
    emit(f"passk{tag}-n-s{seed}-{arm}", payload)
    return code


def measure(model, extra):
    seed, arm, file = parse(model)
    out = WORK / "measure" / f"n-s{seed}-{arm}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "-m", "analysis.measure.run", "--models", f"{arm}={weights(seed, file)}",
           "--eval_dir", str(valmix()), "--out", str(out), "--loss_sets", "val_mix",
           "--measures", "trace", "eig", "density", "entropy", "spectra", "--no_spectra_values",
           "--density_task_problems", "64", *extra]
    code, secs = run(cmd, WORK / f"measure-n-s{seed}-{arm}.log")
    payload = {"kind": "measure", "seed": seed, "arm": arm, "returncode": code, "seconds": secs, "cmd": cmd[1:],
               "log_tail": (WORK / f"measure-n-s{seed}-{arm}.log").read_text()[-3000:]}
    if out.exists():
        payload["measure"] = json.loads(out.read_text())
    emit(f"measure-n-s{seed}-{arm}", payload)
    return code


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=("passk", "measure"))
    p.add_argument("--models", nargs="+", help="seed:arm, e.g. s0:C (A = the stable checkpoint)")
    p.add_argument("--reverse_list", action="store_true",
                   help="measure: configs/stage3/measure_list.json in reverse, skipping a model whose measure.json "
                        "is already on GitHub master (results/stage3/measure-{pod,colab}/; pod M walks it forwards)")
    p.add_argument("--keep_weights", action="store_true")
    p.add_argument("--task_config", help="passk: another frozen task config (e.g. configs/stage4/task_config_x1.json)")
    p.add_argument("--tag", default="", help="passk: suffix of the result name, e.g. x1 -> @@RESULT passkx1-n-s0-B")
    argv = list(sys.argv[1:] if argv is None else argv)
    extra = argv[argv.index("--") + 1:] if "--" in argv else []  # after --: passed to the underlying tool
    args = p.parse_args(argv[:argv.index("--")] if "--" in argv else argv)
    import subprocess as sp
    print(sp.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], capture_output=True,
                 text=True).stdout.strip(), flush=True)
    if args.reverse_list:
        sys.path.insert(0, str(ROOT))
        from train.measure_pod import load_list
        args.models = list(reversed(load_list()))
    if not args.models:
        p.error("give --models or --reverse_list")
    codes = {}
    for model in args.models:
        if args.reverse_list:
            from train.measure_pod import name_of, remote_done
            where = remote_done(name_of(model))
            if where:
                print(f"@@SKIP {model} done: results/stage3/{where}/{name_of(model)}", flush=True)
                continue
        t = time.time()
        if args.what == "passk":
            codes[model] = passk(model, extra, ROOT / args.task_config if args.task_config else TASK_CONFIG, args.tag)
        else:
            codes[model] = measure(model, extra)
        print(f"@@DONE {model} rc={codes[model]} {time.time() - t:.0f}s", flush=True)
        if not args.keep_weights:
            for f in (WORK / "weights").glob("*.pt"):
                f.unlink()
    print("@@ALL", json.dumps(codes), flush=True)


if __name__ == "__main__":
    main()
