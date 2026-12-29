"""Phase 1.5 W1, run ON a GPU VM: post-hoc measurements of existing RL finals (no training).

    python tools/p15_w1.py --plan configs/phase15/w1_plan.json --part K --parts N --out ~/p15/<job>

For every plan item of this part (items i with i % N == K; an item whose ``<out>/<name>/w1.json`` exists is skipped):
1. the final weights (``checkpoints/step_000300``) from the first source that has them: a local path on this VM,
   the Hub repo (public), or a Kaggle kernel output (needs KAGGLE_API_TOKEN, from ~/.p15_env);
2. the init (π_0): Track N from the public Kaggle weights datasets (tools/colab_prerl.weights), Track S a local path;
3. ``analysis.measure.run --measures loss`` on [pre=init, post=final]: val_mix, val_fwe (Track N; Track S has none)
   and tasks, 32 × 16 × 1,024 tokens, seed 4242, so Δ = post − pre is paired on identical tokens  -> loss.json;
4. ``rl.passk_after`` on the final, 64 samples × the 512 eval problems, KL(π ‖ π_0) on 256 greedy completions
   -> passk/passk_after.json;
5. items with ``trace``: ``analysis.measure.run --measures trace entropy`` on the final with Phase 1's pre-RL
   settings (val_mix and tasks, 8 × 16 × 1,024, 20 probes, 2,000 entropy examples)  -> trace.json;
6. ``w1.json``: what ran, the sources used, sha256 of the final's model.safetensors, return codes, seconds.
Downloaded finals are deleted after their item (inits are cached). Every step's log is kept in ``<name>/logs/``.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
HUB = "vivek008g/cooldown-rl-phase1-ckpts"
HOST = os.uname().nodename
# The Kaggle CLI lives in a separate venv on the VMs (installing it into the RL venv could upgrade shared packages).
TOOLS_PY = os.environ.get("P15_TOOLS_PY", str(Path.home() / "venv-tools/bin/python"))


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def run(cmd, log, env=None):
    t = time.time()
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w") as fh:
        code = subprocess.run(cmd, cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT,
                              env={**os.environ, "PYTHONPATH": str(ROOT), "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
                                   **(env or {})}).returncode
    return code, round(time.time() - t, 1)


def finished(path):
    """An analysis.measure.run output that ran to the end (a restarted item keeps its finished steps)."""
    try:
        return json.loads(Path(path).read_text())["meta"]["finished"]
    except Exception:
        return False


def fetch_final(item, work, logs):
    """(local checkpoint dir, source used, downloaded?) or (None, reasons, False)."""
    tried = []
    for src in item["final_sources"]:
        kind, _, where = src.partition(":")
        if kind == "vm":
            host, _, path = where.partition(":")
            if host == HOST and (Path(path) / "model.safetensors").exists():
                return Path(path), src, False
            tried.append(f"{src}: not this VM or missing")
        elif kind == "hub":
            try:
                from huggingface_hub import snapshot_download
                sub = f"runs/{item['name']}/checkpoints/step_000300"
                root = snapshot_download(HUB, allow_patterns=[f"{sub}/*"], cache_dir=str(work / "hf"))
                d = Path(root) / sub
                if (d / "model.safetensors").exists():
                    return d, src, True
                tried.append(f"{src}: not on the Hub")
            except Exception as exc:
                tried.append(f"{src}: {type(exc).__name__}: {str(exc)[:120]}")
        elif kind == "kaggle":
            dest = work / "kaggle" / item["name"]
            pattern = rf".*{item['name']}/checkpoints/step_000300/.*"
            code, _ = run([TOOLS_PY, "-m", "kaggle", "kernels", "output", where, "-p", str(dest),
                           "--file-pattern", pattern, "--page-size", "200", "-q"],
                          logs / f"kaggle-{where.replace('/', '_')}.log")
            hits = sorted(dest.rglob("step_000300/model.safetensors"))
            if code == 0 and hits:
                return hits[0].parent, src, True
            tried.append(f"{src}: rc {code}, {len(hits)} hits")
    return None, tried, False


def init_path(item):
    if item["track"] == "S":
        return Path(item["init"])
    from tools import colab_prerl as fetch
    fetch.WORK = Path.home() / "prerl"
    return fetch.weights(item["seed"], item["init"])


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--plan", required=True)
    p.add_argument("--part", type=int, default=0)
    p.add_argument("--parts", type=int, default=1)
    p.add_argument("--out", required=True)
    p.add_argument("--valmix_n", default=str(Path.home() / "p15data/data/N/val_mix"),
                   help="fetched from the public Kaggle dataset when missing (tools/colab_prerl.valmix)")
    p.add_argument("--valfwe_n", default=str(Path.home() / "p15data/data/N/val_fwe"),
                   help="data/N/val_fwe of the Stage 1 build (copied to the VM; sha256 checked against the manifest)")
    p.add_argument("--valmix_s", default="/workspace/data/data/S/val_mix")
    p.add_argument("--vllm_mem", default="0.08", help="vLLM share of the GPU (the A100 is shared with RL slots)")
    p.add_argument("--micro_batch", default="4")
    p.add_argument("--only", help="comma-separated item names (a smoke run on a few items)")
    p.add_argument("--reverse", action="store_true",
                   help="process the items from the last (a helper that meets another part in the middle)")
    args = p.parse_args(argv)
    plan = json.loads(Path(args.plan).read_text())
    if not Path(args.valmix_n).exists():
        from tools import colab_prerl as fetch
        fetch.WORK = Path(args.valmix_n).parents[2]
        fetch.valmix()
    fwe = sorted(Path(args.valfwe_n).glob("*.bin"))
    want = "a24a08f8a429cce54165c60c4f170da413c43b3643aa96560e158b2e93b6a138"  # Stage 1 manifest, N/val_fwe/fineweb_edu_000.bin
    if [sha256(f) for f in fwe] != [want]:
        raise SystemExit(f"{args.valfwe_n}: expected fineweb_edu_000.bin with sha256 {want[:12]}...")
    items = [it for i, it in enumerate(plan["items"]) if i % args.parts == args.part]
    if args.only:
        wanted = args.only.split(",")
        items = [it for it in plan["items"] if it["name"] in wanted]
    if args.reverse:
        items = items[::-1]
    out = Path(args.out).expanduser()
    work = Path.home() / "p15work"
    out.mkdir(parents=True, exist_ok=True)
    status = 0
    for item in items:
        mine = out / item["name"]
        if (mine / "w1.json").exists():
            print("skip", item["name"], flush=True)
            continue
        # Phase 1.5, 2026-12-29: another W1 job on this VM (a helper part) may have measured it already
        done_elsewhere = [d for d in out.parent.glob(f"p15-w1-part*/{item['name']}/w1.json") if d.parent != mine]
        if done_elsewhere:
            print("skip", item["name"], "(done in", done_elsewhere[0].parent.parent.name + ")", flush=True)
            continue
        logs = mine / "logs"
        logs.mkdir(parents=True, exist_ok=True)
        rec = {"name": item["name"], "host": HOST, "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "steps": {}}
        final, src, downloaded = fetch_final(item, work, logs)
        if final is None:  # not marked done: the queue retries the part later (the VM uploads may still be running)
            (mine / "missing.json").write_text(json.dumps({**rec, "tried": src}, indent=1) + "\n")
            print("MISSING", item["name"], src, flush=True)
            status = 1
            continue
        rec["final"] = {"source": src, "path": str(final), "model_safetensors_sha256": sha256(final / "model.safetensors")}
        init = init_path(item)
        rec["init"] = {"path": str(init), "sha256": sha256(init) if init.is_file() else None}
        track_n = item["track"] == "N"
        sets = ["val_mix", "val_fwe", "tasks"] if track_n else ["val_mix", "tasks"]
        marker = "####" if track_n else "Final answer:"
        loss_cmd = [sys.executable, "-m", "analysis.measure.run", "--models", f"pre={init}", f"post={final}",
                    "--measures", "loss", "--loss_sets", *sets, "--eval_dir", args.valmix_n if track_n else args.valmix_s,
                    "--batches", "32", "--batch_size", "16", "--seq", "1024", "--task_examples", "512",
                    "--task_marker", marker, "--micro_batch", args.micro_batch, "--out", str(mine / "loss.json")]
        if track_n:
            loss_cmd += ["--fwe_dir", args.valfwe_n]
        rec["steps"]["loss"] = (0, "kept") if finished(mine / "loss.json") else run(loss_cmd, logs / "loss.log")
        pk_cmd = [sys.executable, "-m", "rl.passk_after", "--model", str(final), "--task-config", item["task_config"],
                  "--backend", "vllm", "--out", str(mine / "passk"), "--n", "64", "--ref", str(init),
                  "--set", f"vllm_gpu_memory_utilization={args.vllm_mem}"]
        rec["steps"]["passk"] = (0, "kept") if (mine / "passk/passk_after.json").exists() else run(pk_cmd, logs / "passk.log")
        if item.get("trace"):
            tr_cmd = [sys.executable, "-m", "analysis.measure.run", "--models", f"post={final}", "--measures", "trace",
                      "entropy", "--loss_sets", "val_mix", "tasks", "--eval_dir",
                      args.valmix_n if track_n else args.valmix_s, "--batches", "8", "--batch_size", "16",
                      "--seq", "1024", "--task_marker", marker, "--micro_batch", "1",  # memory only (HVP sums exactly)
                      "--out", str(mine / "trace.json")]
            rec["steps"]["trace"] = (0, "kept") if finished(mine / "trace.json") else run(tr_cmd, logs / "trace.log")
        rec["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        rec["ok"] = all(code == 0 for code, _ in rec["steps"].values())
        status = status or (0 if rec["ok"] else 1)
        (mine / "w1.json").write_text(json.dumps(rec, indent=1) + "\n")
        print("done", item["name"], rec["steps"], flush=True)
        if downloaded:
            shutil.rmtree(final, ignore_errors=True)
    return status


if __name__ == "__main__":
    sys.exit(main())
