"""Export a seed's finished Track N models as fp16 weights to a public Kaggle dataset, from the pod.

    python -m train.export_kaggle --seed 0 --runs /workspace/runs --hub_repo vivek008g/cooldown-rl-phase1-ckpts \
        --owner vivekgupta008

Why: the checkpoint repo is private, and a Kaggle kernel can only read it with a Hugging Face secret attached by
hand in the Kaggle editor. The pod already holds KAGGLE_API_TOKEN (a Runpod secret), so it uploads the models
Stage 4 needs (RL, pass@k, measurements on Kaggle's free T4s) to `<owner>/cooldown-phase1-n-s<k>-weights`
(private), which kernels of the same account attach as an input.

One flat file per model, `<run>.pt` = {"model": fp16 state dict, "config": training config, "source": ...}, which
train.load.load_model reads directly (no folders, so nothing depends on how Kaggle unpacks archives). Arm A is the
stable run; D is the merge output (its safetensors weights, with C's training config). Optimizer state stays in the
Hub repo. The dataset is created on the first export and versioned on later ones; `export.json` lists the files with
their sha256.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ARMS = ("stable", "B", "Bp", "C", "D", "F", "E05", "E10", "E25", "E50")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def fp16_blob(run_dir):
    """{"model", "config", "source"} for a training run folder (ckpt.pt) or the merge folder (model.safetensors)."""
    import torch
    run_dir = Path(run_dir)
    if (run_dir / "ckpt.pt").exists():
        ckpt = torch.load(run_dir / "ckpt.pt", map_location="cpu", weights_only=False)
        return {"model": {k: v.to(torch.float16) for k, v in ckpt["model"].items()}, "config": ckpt["config"],
                "source": f"{run_dir.name}/ckpt.pt step {ckpt['step']} tokens {ckpt['tokens']}"}
    if (run_dir / "model.safetensors").exists():
        from train.load import load_model
        merge = json.loads((run_dir / "merge.json").read_text())
        model, _ = load_model(run_dir)  # state_dict() keeps the tied lm_head key that save_pretrained drops
        return {"model": {k: v.to(torch.float16) for k, v in model.state_dict().items()}, "config": merge["config"],
                "source": f"{run_dir.name}: uniform merge of {len(merge['sources'])} snapshots of {merge['source_run']}"}
    return None


def pre(seed):
    return "s" if str(seed) == "s" else f"n-s{int(seed)}"


def build(seed, runs, out, store=None):
    """Write <out>/n-s<k>-<arm>.pt for every finished arm (pulled from the store when missing locally)."""
    import torch
    from train.hub_store import pull
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    files = []
    for arm in ARMS:
        name = f"{pre(seed)}-{arm}"
        folder = Path(runs) / name
        if store is not None and not ((folder / "ckpt.pt").exists() or (folder / "model.safetensors").exists()):
            pull(store, name, folder)
        segment = folder / "segment.json"
        if (folder / "ckpt.pt").exists() and not (segment.exists() and json.loads(segment.read_text()).get("finished")):
            continue  # unfinished training run: not exported
        blob = fp16_blob(folder)
        if blob is None:
            continue
        torch.save(blob, out / f"{name}.pt")
        files.append({"file": f"{name}.pt", "sha256": sha256(out / f"{name}.pt"), "source": blob["source"]})
    (out / "export.json").write_text(json.dumps({"seed": seed, "files": files}, indent=2) + "\n")
    return files


def upload(out, owner, seed, kaggle_cmd=None):
    """Create the private dataset, or add a version if it exists. Returns (action, returncode)."""
    kaggle_cmd = kaggle_cmd or [sys.executable, "-m", "kaggle"]
    slug = f"cooldown-phase1-{pre(seed)}-weights"
    (Path(out) / "dataset-metadata.json").write_text(json.dumps(
        {"title": slug, "id": f"{owner}/{slug}", "licenses": [{"name": "CC0-1.0"}]}, indent=2) + "\n")
    exists = subprocess.run([*kaggle_cmd, "datasets", "files", f"{owner}/{slug}"], capture_output=True, text=True)
    if exists.returncode == 0 and "404" not in exists.stdout + exists.stderr:
        cmd, action = [*kaggle_cmd, "datasets", "version", "-p", str(out), "-m", f"seed {seed} models", "-q"], "version"
    else:
        cmd, action = [*kaggle_cmd, "datasets", "create", "-p", str(out), "-q", "--public"], "create"  # public by the human's request, 2026-12-27
    done = subprocess.run(cmd, capture_output=True, text=True)
    print(json.dumps({"dataset": f"{owner}/{slug}", "action": action, "returncode": done.returncode,
                      "stderr": done.stderr[-300:]}), flush=True)
    return action, done.returncode


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--seed", required=True, help="Track N seed 0-2, or s for Track S")
    p.add_argument("--runs", default="/workspace/runs")
    p.add_argument("--hub_repo")
    p.add_argument("--owner", default="vivekgupta008")
    p.add_argument("--out", help="default <runs>/kaggle-n-s<k>")
    args = p.parse_args(argv)
    from train.hub_store import open_store
    store = open_store(args.hub_repo) if args.hub_repo else None
    out = Path(args.out or Path(args.runs) / f"kaggle-{pre(args.seed)}")
    if out.exists():
        shutil.rmtree(out)
    files = build(args.seed, args.runs, out, store)
    if not files:
        print("nothing to export", flush=True)
        return 1
    _, code = upload(out, args.owner, args.seed)
    return code


if __name__ == "__main__":
    sys.exit(main())
