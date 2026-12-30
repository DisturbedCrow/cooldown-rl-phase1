"""Phase 1.6 measurements of fine-tuned finals (P1.2 k-runs, P1.3 W5/A31 k = 4 finals, P3.4 step-1,500 finals), ON a GPU VM.

    python tools/p16_final_measure.py --plan <json> [--only a,b] --out ~/p15/<job>

Plan items: W1's format (``name, track, seed, init, task_config, final_sources``) plus ``step`` (default 300),
``init_sha256`` (the run's committed config value; checked against the init's state_sha256) and ``l512`` (bool).
Per item, into ``<out>/<name>/`` (W1's commands, unchanged settings):
  * ``loss32.json``: analysis.measure.run --measures loss on [pre = init, post = final], val_fwe only, L32 (2 x 16 x 1,024,
    seed 4242: the first 32 of W1's sequences; PREREG L32);
  * ``loss.json`` (when ``l512``): W1's L512 losses (val_mix, val_fwe, tasks; 32 x 16 x 1,024; 512 task examples);
  * ``passk/passk_after.json``: rl.passk_after, 64 samples x 512 eval problems, KL(pi || pi_0) on 256 greedy completions;
  * ``fm.json``: sources, sha256s, ||theta_final - theta_0|| recomputed in fp32, return codes, seconds.
"""
import argparse
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import p15_w1 as W  # noqa: E402

HUB = W.HUB


def fetch_step(item, step, work, logs):
    """A step other than 300: only from the Hub (runs/<name>/checkpoints/step_NNNNNN)."""
    if step == 300:
        return W.fetch_final(item, work, logs)
    from huggingface_hub import snapshot_download
    sub = f"runs/{item['name']}/checkpoints/step_{step:06d}"
    try:
        root = snapshot_download(HUB, allow_patterns=[f"{sub}/*"], ignore_patterns=[f"{sub}/trainer_state.pt"],
                                 cache_dir=str(work / "hf"))
        d = Path(root) / sub
        if (d / "model.safetensors").exists():
            return d, "hub", True
        return None, [f"hub: {sub} not there"], False
    except Exception as exc:
        return None, [f"hub: {type(exc).__name__}: {str(exc)[:120]}"], False


def norm_and_sha(init, final):
    import torch
    from rl.policy import state_sha256
    from train.load import load_model
    m0, _ = load_model(init, device="cpu", dtype=torch.float32)
    m1, _ = load_model(final, device="cpu", dtype=torch.float32)
    p1 = dict(m1.named_parameters())
    sq = sum(float((p1[n].detach() - p.detach()).double().pow(2).sum()) for n, p in m0.named_parameters())
    return math.sqrt(sq), state_sha256(m0)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--plan", required=True)
    p.add_argument("--only")
    p.add_argument("--out", required=True)
    p.add_argument("--valmix_n", default=str(Path.home() / "p15data/data/N/val_mix"))
    p.add_argument("--valfwe_n", default=str(Path.home() / "p15data/data/N/val_fwe"))
    p.add_argument("--vllm_mem", default="0.08")
    args = p.parse_args(argv)
    plan = json.loads((ROOT / args.plan if not Path(args.plan).is_absolute() else Path(args.plan)).read_text())
    items = plan["items"]
    if args.only:
        items = [it for it in items if it["name"] in args.only.split(",")]
    from tools import colab_prerl as fetch
    if not Path(args.valmix_n).exists():
        fetch.WORK = Path(args.valmix_n).parents[2]
        fetch.valmix()
    if not sorted(Path(args.valfwe_n).glob("*.bin")):
        from huggingface_hub import hf_hub_download
        Path(args.valfwe_n).mkdir(parents=True, exist_ok=True)
        shutil.copyfile(hf_hub_download(HUB, "data/N/val_fwe/fineweb_edu_000.bin"),
                        Path(args.valfwe_n) / "fineweb_edu_000.bin")
    want = "a24a08f8a429cce54165c60c4f170da413c43b3643aa96560e158b2e93b6a138"
    if [W.sha256(f) for f in sorted(Path(args.valfwe_n).glob("*.bin"))] != [want]:
        raise SystemExit(f"{args.valfwe_n}: not the Stage 1 val_fwe shard")
    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    work = Path.home() / "p16work/fm" / out.name  # per job: a sibling job's cleanup never touches these files
    status = 0
    for item in items:
        mine = out / item["name"]
        if (mine / "fm.json").exists() and json.loads((mine / "fm.json").read_text()).get("ok"):
            print("skip", item["name"], flush=True)
            continue
        logs = mine / "logs"
        logs.mkdir(parents=True, exist_ok=True)
        step = item.get("step", 300)
        rec = {"name": item["name"], "step": step, "host": os.uname().nodename,
               "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "steps": {}}
        final, src, downloaded = fetch_step(item, step, work, logs)
        if final is None:
            rec.update({"ok": False, "missing": src})
            (mine / "fm.json").write_text(json.dumps(rec, indent=1) + "\n")
            print("MISSING", item["name"], src, flush=True)
            status = 1
            continue
        if item.get("init_sha256") == "hub-config":  # a run pushed by its lane: its config.json on the Hub
            from huggingface_hub import hf_hub_download
            cfg = json.loads(Path(hf_hub_download(HUB, f"runs/{item['name']}/config.json", force_download=True)).read_text())
            item = {**item, "init_sha256": cfg["run"]["init_sha256"]}
        init = W.init_path(item)
        norm, sha0 = norm_and_sha(init, final)
        rec.update({"final": {"source": src, "path": str(final),
                              "model_safetensors_sha256": W.sha256(final / "model.safetensors")},
                    "init": {"path": str(init), "state_sha256": sha0}, "norm": norm,
                    "init_sha256_expected": item.get("init_sha256")})
        if item.get("init_sha256") and item["init_sha256"] != sha0:
            rec.update({"ok": False, "error": f"init_sha256 {item['init_sha256']} != {sha0}"})
            (mine / "fm.json").write_text(json.dumps(rec, indent=1) + "\n")
            status = 1
            continue
        base = [sys.executable, "-m", "analysis.measure.run", "--models", f"pre={init}", f"post={final}",
                "--measures", "loss", "--seq", "1024", "--micro_batch", "4", "--fwe_dir", args.valfwe_n]
        c32 = base + ["--loss_sets", "val_fwe", "--batches", "2", "--batch_size", "16", "--out", str(mine / "loss32.json")]
        rec["steps"]["loss32"] = (0, "kept") if W.finished(mine / "loss32.json") else W.run(c32, logs / "loss32.log")
        if item.get("l512"):
            c512 = base + ["--loss_sets", "val_mix", "val_fwe", "tasks", "--eval_dir", args.valmix_n, "--batches", "32",
                           "--batch_size", "16", "--task_examples", "512", "--task_marker", "####",
                           "--out", str(mine / "loss.json")]
            rec["steps"]["loss512"] = (0, "kept") if W.finished(mine / "loss.json") else W.run(c512, logs / "loss.log")
        pk = [sys.executable, "-m", "rl.passk_after", "--model", str(final), "--task-config", item["task_config"],
              "--backend", "vllm", "--out", str(mine / "passk"), "--n", "64", "--ref", str(init),
              "--set", f"vllm_gpu_memory_utilization={args.vllm_mem}"]
        rec["steps"]["passk"] = (0, "kept") if (mine / "passk/passk_after.json").exists() else W.run(pk, logs / "passk.log")
        rec["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        rec["ok"] = all(code == 0 for code, _ in rec["steps"].values())
        status = status or (0 if rec["ok"] else 1)
        (mine / "fm.json").write_text(json.dumps(rec, indent=1) + "\n")
        print("done", item["name"], rec["steps"], flush=True)
        if downloaded:  # the whole per-job download cache (snapshot links and their blobs)
            shutil.rmtree(work, ignore_errors=True)
    return status


if __name__ == "__main__":
    sys.exit(main())
