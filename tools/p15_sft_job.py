"""Phase 1.5 SFT job, run ON a GPU VM by the queue (W2, W4, W7): fetch the init and the loss-set data, run sft.sft,
upload the run (logs + final checkpoint) to the Hub repo.

    python tools/p15_sft_job.py --name p15-w2-n-s0-B-lr3e-5 --init n-s0-B.pt --seed 0 --lr 3e-5 \\
        --task_config configs/stage4/task_config_track_n.json --out ~/p15/<name> [--steps 300] [--set KEY=VALUE ...]

Track N inits come from the public Kaggle weights datasets (tools/colab_prerl.weights); a path is used as is;
hub:<run> is that run's final weights in the public checkpoint repo (W7's s15-stable, s15-B, ...).
val_mix from the public Kaggle dataset, val_fwe from ~/p15data (sha256-checked by tools/p15_w1.py's rule).
--track S (W7, PREREG A22): Track S's val_mix shards from the public checkpoint repo (sha256-checked against the committed
results/stage1/S-manifest-final.json); its val_fwe analogue is val_mix's FineWeb-Edu shard alone (smollm_fwe_dedup_000.bin), as Track N's
val_fwe is its web text without the task data.
The SFT recipe is sft.sft's (PREREG R8); --set passes engineering values (vLLM memory share, micro-batch).
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
HUB = "vivek008g/cooldown-rl-phase1-ckpts"
VAL_FWE_SHA = "a24a08f8a429cce54165c60c4f170da413c43b3643aa96560e158b2e93b6a138"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--name", required=True)
    p.add_argument("--init", required=True)
    p.add_argument("--seed", type=int, default=0, help="pretraining seed of the init (which weights dataset)")
    p.add_argument("--lr", type=float, required=True)
    p.add_argument("--task_config", required=True)
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--set", nargs="*", default=[])
    p.add_argument("--out", required=True)
    p.add_argument("--no_push", action="store_true")
    p.add_argument("--track", choices=["N", "S"], default="N")
    p.add_argument("--drop_after_push", action="store_true",
                   help="Phase 1.6: once the final is on the Hub (checked by listing it), delete the local checkpoints "
                        "and init_hf (the VM disk is finite); off by default (Phase 1.5's behaviour)")
    args = p.parse_args(argv)
    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    from tools import colab_prerl as fetch
    from tools.p15_w1 import sha256
    init = Path(args.init)
    if args.init.startswith("hub:"):
        from tools.colab_rl import hub_weights
        init = hub_weights(args.init[4:], Path.home() / "prerl")
    elif not init.exists():
        fetch.WORK = Path.home() / "prerl"
        init = fetch.weights(args.seed, args.init)
    if args.track == "S":
        val_mix, val_fwe = track_s_data(Path.home() / "p15data/data/S")
        return run_sft(args, out, init, val_mix, val_fwe)
    data = Path.home() / "p15data/data/N"
    if not (data / "val_mix").exists():
        fetch.WORK = Path.home() / "p15data"
        fetch.valmix()
    if not sorted((data / "val_fwe").glob("*.bin")):  # a VM without it (an Azure T4): the public Hub copy
        import shutil
        from huggingface_hub import hf_hub_download
        (data / "val_fwe").mkdir(parents=True, exist_ok=True)
        shutil.copyfile(hf_hub_download(HUB, "data/N/val_fwe/fineweb_edu_000.bin"), data / "val_fwe/fineweb_edu_000.bin")
    fwe = sorted((data / "val_fwe").glob("*.bin"))
    if [sha256(f) for f in fwe] != [VAL_FWE_SHA]:
        raise SystemExit(f"{data / 'val_fwe'}: missing or not the Stage 1 shard")
    return run_sft(args, out, init, data / "val_mix", data / "val_fwe")


def track_s_data(data):
    """Track S's val_mix (4 shards, sha256 = the committed manifest) and the FineWeb-Edu shard alone as val_fwe."""
    import shutil
    from huggingface_hub import hf_hub_download
    from tools.p15_w1 import sha256
    data.mkdir(parents=True, exist_ok=True)
    want = track_s_val_files(json.loads((ROOT / "results/stage1/S-manifest-final.json").read_text()))
    (data / "val_mix").mkdir(exist_ok=True)
    for name, digest in sorted(want.items()):
        dest = data / "val_mix" / name
        if not dest.exists() or sha256(dest) != digest:
            shutil.copyfile(hf_hub_download(HUB, f"data/S/val_mix/{name}"), dest)
        if sha256(dest) != digest:
            raise SystemExit(f"{dest}: sha256 does not match Track S's manifest")
    (data / "val_fwe").mkdir(exist_ok=True)
    fwe = data / "val_fwe" / "smollm_fwe_dedup_000.bin"
    if not fwe.exists():
        shutil.copyfile(data / "val_mix" / fwe.name, fwe)
    return data / "val_mix", data / "val_fwe"


def track_s_val_files(manifest):
    """{file name: sha256} of every val_mix shard listed anywhere in the manifest."""
    found = {}

    def walk(x):
        if isinstance(x, dict):
            if "/val_mix/" in str(x.get("file", "")) and x.get("sha256"):
                found[Path(x["file"]).name] = x["sha256"]
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
    walk(manifest)
    if not found:
        raise SystemExit("Track S manifest lists no val_mix shards")
    return found


def run_sft(args, out, init, val_mix, val_fwe):
    run = out / "run"
    cmd = [sys.executable, "-m", "sft.sft", "--init", str(init), "--task-config", args.task_config, "--lr", str(args.lr),
           "--backend", "vllm", "--out", str(run), "--set", f"steps={args.steps}", f"val_mix_dir={val_mix}",
           f"val_fwe_dir={val_fwe}", *args.set]
    print(json.dumps({"cmd": cmd[1:]}), flush=True)
    code = subprocess.run(cmd, cwd=ROOT, env={**os.environ, "PYTHONPATH": str(ROOT)}).returncode
    seg = run / "segment.json"
    finished = seg.exists() and json.loads(seg.read_text()).get("finished")
    if code == 0 and finished and not args.no_push:
        from huggingface_hub import HfApi
        last = sorted((run / "checkpoints").glob("step_*"))[-1].name
        HfApi().upload_folder(repo_id=HUB, folder_path=str(run), path_in_repo=f"runs/{args.name}",
                              allow_patterns=["*.json", "*.jsonl", f"checkpoints/{last}/*"],
                              commit_message=f"Phase 1.5 SFT {args.name}")
        print("pushed", args.name, last, flush=True)
        if getattr(args, "drop_after_push", False):
            files = set(HfApi().list_repo_files(HUB))
            if f"runs/{args.name}/checkpoints/{last}/model.safetensors" in files:
                import shutil
                shutil.rmtree(run / "checkpoints", ignore_errors=True)
                shutil.rmtree(run / "init_hf", ignore_errors=True)
                print("local checkpoints dropped (final listed on the Hub)", flush=True)
    return 0 if code == 0 and finished else (code or 1)


if __name__ == "__main__":
    sys.exit(main())
