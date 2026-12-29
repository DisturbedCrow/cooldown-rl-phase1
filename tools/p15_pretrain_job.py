"""Phase 1.5 pretraining job (W6 seeds 3-5, W7 Track S at SmolLM2's batch), run ON the A100 by the queue.

    python tools/p15_pretrain_job.py --plan tracks15 --out ~/p15/<name>                      # W7 (PREREG A5)
    python tools/p15_pretrain_job.py --plan seed --seeds 3 4 5 --arms B C --out ~/p15/<name>  # W6 (PREREG A9.3)
    python tools/p15_pretrain_job.py --plan arms --seeds 3 --arms E05 E10 E25 E50 --out ~/p15/<name>  # W6 E arms (A27)

Runs Phase 1's chain (``train.runpod_chain``) with Phase 1's pod software (``~/venv-pt``: torch 2.8.0+cu129,
transformers 4.57.6), into /workspace/runs15, pushing every job folder to the (public) checkpoint repo as it goes.
Track N data (W6) comes from the Stage 1 data kernel output (Kaggle, sha256 checked against its manifest); Track S data
(W7) is on the VM already; the converted SmolLM2 checkpoint is fetched by the chain itself. Everything resumes from
the newest checkpoint after a Spot eviction (the chain's own resume).

W6 seeds run one after another (several pretraining runs time-sharing the GPU with W1's vLLM measurements slow
everything down), and a finished seed's large files are deleted from the VM only after every one of them is on the Hub
with the same sha256 (the VM's disk does not hold three seeds plus W7); its logs stay. A seed marked done is skipped on
a retry.

``--plan arms`` (PREREG A27) branches more arms from a seed's finished stable run (pulled from the Hub when the VM
no longer holds it), one chain call per arm; each arm's large files are deleted from the VM as soon as the Hub holds
them with the same sha256 (several of these jobs share the VM's disk), and an arm marked done is skipped on a retry.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
HUB = "vivek008g/cooldown-rl-phase1-ckpts"
PY = str(Path.home() / "venv-pt/bin/python")
TOOLS_PY = str(Path.home() / "venv-tools/bin/python")
DATA = Path("/workspace/data/data")
RUNS = "/workspace/runs15"
N_DATA_ID = "c993a4d38e1b98bbca23234f9c4d5fd922d0adac10b2f1c44db3f28f47724360"  # Phase 1 n-s1/n-s2-stable ckpt.json
PEAK_LR_N = "0.002"  # results/stage2/lr_pick.json "pick" (Phase 1's pre-registered Track N LR)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def track_n_data():
    root = DATA / "N"
    if (root / "manifest.json").exists() and (root / ".verified").exists():
        return root
    subprocess.run([TOOLS_PY, "-m", "kaggle", "kernels", "output", "vivekgupta008/cooldown-phase1-s1-data-n/1", "-p",
                    str(DATA.parent), "--file-pattern", r".*N/(train/.*\.bin|val_mix/.*\.bin|val_fwe/.*\.bin|manifest\.json)$",
                    "-q", "--page-size", "200"], check=True)
    found = sorted(DATA.parent.rglob("N/manifest.json"))
    if not found:
        raise SystemExit("Track N data: manifest.json not found after the download")
    root = found[0].parent
    manifest = json.loads((root / "manifest.json").read_text())
    for f in manifest["files"]:
        path = root.parent / f["file"]
        if not path.exists() or sha256(path) != f["sha256"]:
            raise SystemExit(f"Track N data: {f['file']} missing or sha256 mismatch")
    joined = "".join(f["file"] + f["sha256"] for f in manifest["files"] if "/train/" in "/" + f["file"])
    if hashlib.sha256(joined.encode()).hexdigest() != N_DATA_ID:
        raise SystemExit("Track N data: data_id differs from Phase 1's seeds 1-2 (not the data they trained on)")
    (root / ".verified").write_text("all shards match the Stage 1 manifest; data_id = Phase 1's seeds 1-2\n")
    return root


def prune_after_push(names):
    """Push each run folder once more, then delete its large files whose sha256 the Hub holds; True when all match."""
    sys.path.insert(0, str(ROOT))
    from train.hub_store import open_store, push, sha256 as hsha
    store = open_store(HUB, private=False)
    ok = True
    for name in names:
        run = Path(RUNS) / name
        if not run.is_dir():
            continue
        push(run, store)
        remote = store.remote_hashes(f"runs/{name}")
        for path in sorted(run.rglob("*")):
            if not path.is_file() or path.stat().st_size < (8 << 20):
                continue
            if remote.get(f"runs/{name}/{path.relative_to(run).as_posix()}") == hsha(path):
                path.unlink()
            else:
                ok = False
                print(json.dumps({"kept": str(path), "why": "not on the Hub with the same sha256"}), flush=True)
    return ok


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--plan", required=True, choices=("tracks15", "seed", "arms"))
    p.add_argument("--seeds", type=int, nargs="*", default=[])
    p.add_argument("--arms", nargs="*", default=["B", "C"])
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)
    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    if args.plan == "tracks15":
        return chain(["--plan", "tracks15"], DATA / "S", "p15-w7", out)
    data = track_n_data()
    if args.plan == "arms":
        return arms(args.seeds, args.arms, data, out)
    for seed in args.seeds:
        done = out / f"seed{seed}.done"
        if done.exists():
            continue
        code = chain(["--plan", "seed", "--seed", str(seed), "--peak_lr", PEAK_LR_N, "--arms", *args.arms], data,
                     f"p15-w6-s{seed}", out)
        if code:
            return code
        names = [f"n-s{seed}-{a}" for a in ("stable", *args.arms, *(["D"] if "C" in args.arms else []))]
        pruned = prune_after_push(names)
        done.write_text(json.dumps({"seed": seed, "runs": names, "pruned": pruned}) + "\n")
    return 0


def arms(seeds, names, data, out):
    for seed in seeds:
        for arm in names:
            done = out / f"seed{seed}-{arm}.done"
            if done.exists():
                continue
            code = chain(["--plan", "arms", "--seed", str(seed), "--peak_lr", PEAK_LR_N, "--arms", arm], data,
                         f"p15-w6-s{seed}-{arm}", out)
            if code:
                return code
            pruned = prune_after_push([f"n-s{seed}-{arm}"])
            done.write_text(json.dumps({"seed": seed, "run": f"n-s{seed}-{arm}", "pruned": pruned}) + "\n")
        prune_after_push([f"n-s{seed}-stable"])  # the parent pulled for the branches; the Hub keeps its copy
    return 0


def chain(plan_args, data, tag, out):
    cmd = [PY, "-m", "train.runpod_chain", *plan_args, "--hub_repo", HUB, "--pod_tag", tag, "--data_dir", str(data),
           "--runs", RUNS]
    print(json.dumps({"cmd": cmd}), flush=True)
    code = subprocess.run(cmd, cwd=ROOT, env={**os.environ, "PYTHONPATH": str(ROOT)}).returncode
    log = Path(RUNS) / f"pod-{tag}" / "chain.json"
    if log.exists():
        (out / f"chain-{tag}.json").write_text(log.read_text())
    return code

if __name__ == "__main__":
    sys.exit(main())
