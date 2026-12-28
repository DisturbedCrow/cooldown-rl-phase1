"""Phase 1.5 pretraining job (W6 seeds 3-5, W7 Track S at SmolLM2's batch), run ON the A100 by the queue.

    python tools/p15_pretrain_job.py --plan tracks15 --out ~/p15/<name>                      # W7 (PREREG A5)
    python tools/p15_pretrain_job.py --plan seed --seed 3 --arms B C --out ~/p15/<name>      # W6 (PREREG A9.3)

Runs Phase 1's chain (``train.runpod_chain``) with Phase 1's pod software (``~/venv-pt``: torch 2.8.0+cu129,
transformers 4.57.6), into /workspace/runs15, pushing every job folder to the (public) checkpoint repo as it goes.
Track N data (W6) comes from the Stage 1 data kernel output (Kaggle, sha256 checked against its manifest); Track S data
(W7) is on the VM already; the converted SmolLM2 checkpoint is fetched by the chain itself. Everything resumes from
the newest checkpoint after a Spot eviction (the chain's own resume).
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
    (root / ".verified").write_text("all shards match the Stage 1 manifest\n")
    return root


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--plan", required=True, choices=("tracks15", "seed"))
    p.add_argument("--seed", type=int)
    p.add_argument("--arms", nargs="*", default=["B", "C"])
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)
    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    if args.plan == "tracks15":
        data, tag = DATA / "S", "p15-w7"
        cmd = [PY, "-m", "train.runpod_chain", "--plan", "tracks15"]
    else:
        data, tag = track_n_data(), f"p15-w6-s{args.seed}"
        cmd = [PY, "-m", "train.runpod_chain", "--plan", "seed", "--seed", str(args.seed), "--peak_lr", PEAK_LR_N,
               "--arms", *args.arms]
    cmd += ["--hub_repo", HUB, "--pod_tag", tag, "--data_dir", str(data), "--runs", RUNS]
    print(json.dumps({"cmd": cmd}), flush=True)
    code = subprocess.run(cmd, cwd=ROOT, env={**os.environ, "PYTHONPATH": str(ROOT)}).returncode
    chain = Path(RUNS) / f"pod-{tag}" / "chain.json"
    if chain.exists():
        (out / "chain.json").write_text(chain.read_text())
    return code


if __name__ == "__main__":
    sys.exit(main())
