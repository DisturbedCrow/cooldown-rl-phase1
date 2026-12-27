"""Fail-fast checks at pod start, in this order (launch-1 prompt §2.4); the first failure stops everything.

    1 gpu       nvidia-smi shows exactly one GPU and it is an RTX 4090
    2 disk      at least 25 GB free where the runs are written
    3 hf_write  HF_TOKEN can write to the checkpoint repo: push a 1-byte runs/_probe/probe.txt, then delete it
    4 kaggle    KAGGLE_API_TOKEN can read the data kernel: download manifest.json only, and it matches the
                committed results/stage1/N-manifest.json (file list, token counts, sha256)
    5 data      download the data (if not already present) and every shard's sha256 matches that manifest
    6 eval      val_mix and val_fwe exist with the expected token counts (20M and 5M), train with 1.2B
    7 warmup    20 steps at the real sweep config on real data from local disk: median tok/s of steps 11-20 is
                >= 150,000 (STAGE0B_RUNPOD.md "what would change my mind"), and the torch.compile warm-up succeeded

Each check prints one "[PREFLIGHT k/7] name: PASS|FAIL detail" line; the results go to <runs>/pod-checks.json.
Called by `python -m train.runpod_chain ... --pod_checks`; runpod/track_n.sh terminates the pod on a failure.
The data kernel is pinned to version 1: version 2 is the quick-save that only made the notebook public, and
`kaggle kernels output` without a version downloads that version's (empty) outputs (tested 2026-12-27).
"""
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
DATA_KERNEL = "vivekgupta008/cooldown-phase1-s1-data-n/1"
MANIFEST = ROOT / "results/stage1/N-manifest.json"
EXPECTED_TOKENS = {"train": 1_200_000_000, "val_mix": 20_000_000, "val_fwe": 5_000_000}


def sha256(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def same_files(a, b):
    key = lambda m: [(f["file"], f["tokens"], f["sha256"]) for f in m["files"]]  # noqa: E731
    return key(a) == key(b)


def check_gpu(gpu_cmd, expect):
    out = subprocess.run(gpu_cmd, capture_output=True, text=True)
    names = [l.strip() for l in out.stdout.splitlines() if l.strip()]
    ok = out.returncode == 0 and len(names) == 1 and expect in names[0]
    return ok, f"{len(names)} GPU(s): {names}"


def check_disk(path, min_gb):
    free = shutil.disk_usage(path).free / 1e9
    return free >= min_gb, f"{free:.1f} GB free at {path} (need {min_gb})"


def check_hf_write(store, runs):
    if store is None:
        return False, "no checkpoint repo given"
    probe = Path(runs) / "_probe" / "probe.txt"
    probe.parent.mkdir(parents=True, exist_ok=True)
    probe.write_text("1")
    try:
        store.upload_many([(probe, "runs/_probe/probe.txt")], message="pod write probe")
        store.delete("runs/_probe/probe.txt")
    except Exception as exc:
        return False, f"{type(exc).__name__}: {str(exc)[:200]}"
    finally:
        shutil.rmtree(probe.parent, ignore_errors=True)
    return True, "wrote and deleted runs/_probe/probe.txt"


def kaggle_output(kaggle_cmd, kernel, dest, pattern=None):
    cmd = [*kaggle_cmd, "kernels", "output", kernel, "-p", str(dest), "--force", "-q"]
    if pattern:
        cmd += ["--file-pattern", pattern]
    return subprocess.run(cmd, capture_output=True, text=True)


def check_kaggle(kaggle_cmd, kernel, manifest):
    with tempfile.TemporaryDirectory() as tmp:
        out = kaggle_output(kaggle_cmd, kernel, tmp, r"manifest\.json$")
        found = list(Path(tmp).rglob("manifest.json"))
        if out.returncode != 0 or not found:
            return False, f"exit {out.returncode}, manifest.json {'found' if found else 'not downloaded'}"
        remote = json.loads(found[0].read_text())
    ok = same_files(remote, manifest)
    return ok, f"{kernel}: manifest.json {'matches' if ok else 'DIFFERS FROM'} the committed manifest"


def check_data(kaggle_cmd, kernel, manifest, data_root):
    base = Path(data_root) / "data"
    missing = [f for f in manifest["files"] if not (base / f["file"]).exists()]
    started = time.monotonic()
    if missing:
        out = kaggle_output(kaggle_cmd, kernel, data_root)
        if out.returncode != 0:
            return False, f"download failed: exit {out.returncode} {out.stderr[-200:]}"
    bad = [f["file"] for f in manifest["files"]
           if not (base / f["file"]).exists() or sha256(base / f["file"]) != f["sha256"]]
    return not bad, (f"{len(manifest['files'])} shards, sha256 all match ({time.monotonic() - started:.0f} s)"
                     if not bad else f"HASH MISMATCH or missing: {bad}")


def check_eval(manifest, data_root, expected):
    base = Path(data_root) / "data" / manifest["track"]
    got = {}
    for split in expected:
        files = sorted((base / split).glob("*.bin")) if (base / split).is_dir() else []
        got[split] = sum(f.stat().st_size for f in files) // 2
    ok = got == expected
    return ok, f"tokens per split {got} (expected {expected})"


def check_warmup(config, data_dir, runs, min_tok_s, steps=20):
    out = Path(runs) / "_warmup"
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    # Real-size evals inside the warm-up: one periodic eval at step 10 and a full-val slice at the end, so the eval
    # memory on top of training memory is tested before any real job (a 24 GB 4090 OOM'd at the first eval).
    evals = {n: str(Path(data_dir) / n) for n in ("val_mix", "val_fwe") if (Path(data_dir) / n).is_dir()}
    step_tokens = config["micro_batch"] * config["accum"] * config["seq"]
    cfg = {**config, "data_dir": str(Path(data_dir) / "train"), "eval_dirs": evals or None,
           "eval_every_tokens": 10 * step_tokens if evals else 0, "total_tokens": steps * step_tokens,
           "final_eval_batches": 2}
    (out / "cfg.json").write_text(json.dumps(cfg))
    proc = subprocess.run([sys.executable, "-m", "train.pretrain", "--config", str(out / "cfg.json"), "--out",
                           str(out), "--log_every", "0"],
                          cwd=ROOT, env={**os.environ, "PYTHONPATH": str(ROOT)}, capture_output=True, text=True)
    if proc.returncode != 0:
        detail = f"warm-up failed (compile={cfg.get('compile')}): {proc.stdout[-300:]} {proc.stderr[-300:]}"
        shutil.rmtree(out, ignore_errors=True)
        return False, detail
    with (out / "train_log.csv").open() as f:
        rates = [float(r["tok_per_s"]) for r in csv.DictReader(f)][10:steps]
    evals_run = len((out / "eval.jsonl").read_text().splitlines()) if (out / "eval.jsonl").exists() else 0
    shutil.rmtree(out, ignore_errors=True)
    rate = statistics.median(rates) if rates else 0.0
    ok = rate >= min_tok_s and (evals_run >= 2 or not evals)
    return ok, (f"median {rate:,.0f} tok/s over steps 11-{steps} (need {min_tok_s:,}), "
                               f"compile={cfg.get('compile')}, evals at real size run: {evals_run}")


def sweep_config():
    job = json.loads((ROOT / "configs/stage2/lr_sweep_a.json").read_text())["jobs"][0]
    from train.pretrain import default_config
    return default_config(**job["config"])


def run_all(store, data_root, runs, gpu_cmd=None, expect_gpu=None, min_disk_gb=25, kaggle_cmd=None,
            kernel=DATA_KERNEL, manifest_path=MANIFEST, expected_tokens=None, warmup_config=None,
            min_tok_s=150_000, disk_path=None):
    """Run checks 1-7 in order; stop at the first failure. Returns True when all pass."""
    gpu_cmd = gpu_cmd or ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"]
    kaggle_cmd = kaggle_cmd or [sys.executable, "-m", "kaggle"]
    manifest = json.loads(Path(manifest_path).read_text())
    data_dir = Path(data_root) / "data" / manifest["track"]
    Path(runs).mkdir(parents=True, exist_ok=True)
    checks = [
        ("gpu", lambda: check_gpu(gpu_cmd, expect_gpu or os.environ.get("POD_EXPECT_GPU", "4090"))),
        ("disk", lambda: check_disk(disk_path or runs, min_disk_gb)),
        ("hf_write", lambda: check_hf_write(store, runs)),
        ("kaggle", lambda: check_kaggle(kaggle_cmd, kernel, manifest)),
        ("data", lambda: check_data(kaggle_cmd, kernel, manifest, data_root)),
        ("eval", lambda: check_eval(manifest, data_root, expected_tokens or EXPECTED_TOKENS)),
        ("warmup", lambda: check_warmup(warmup_config or sweep_config(), data_dir, runs, min_tok_s)),
    ]
    results = []
    for k, (name, fn) in enumerate(checks, start=1):
        try:
            ok, detail = fn()
        except Exception as exc:
            ok, detail = False, f"{type(exc).__name__}: {str(exc)[:200]}"
        results.append({"check": name, "ok": ok, "detail": detail})
        print(f"[PREFLIGHT {k}/{len(checks)}] {name}: {'PASS' if ok else 'FAIL'} {detail}", flush=True)
        if not ok:
            break
    (Path(runs) / "pod-checks.json").write_text(json.dumps(results, indent=2) + "\n")
    return len(results) == len(checks) and all(r["ok"] for r in results)
