"""Phase 1.5 SFT job, run ON a GPU VM by the queue (W2, W4, W7): fetch the init and the loss-set data, run sft.sft,
upload the run (logs + final checkpoint) to the Hub repo.

    python tools/p15_sft_job.py --name p15-w2-n-s0-B-lr3e-5 --init n-s0-B.pt --seed 0 --lr 3e-5 \\
        --task_config configs/stage4/task_config_track_n.json --out ~/p15/<name> [--steps 300] [--set KEY=VALUE ...]

Track N inits come from the public Kaggle weights datasets (tools/colab_prerl.weights); a path is used as is.
val_mix from the public Kaggle dataset, val_fwe from ~/p15data (sha256-checked by tools/p15_w1.py's rule).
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
    args = p.parse_args(argv)
    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    from tools import colab_prerl as fetch
    from tools.p15_w1 import sha256
    init = Path(args.init)
    if not init.exists():
        fetch.WORK = Path.home() / "prerl"
        init = fetch.weights(args.seed, args.init)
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
    run = out / "run"
    cmd = [sys.executable, "-m", "sft.sft", "--init", str(init), "--task-config", args.task_config, "--lr", str(args.lr),
           "--backend", "vllm", "--out", str(run), "--set", f"steps={args.steps}", f"val_mix_dir={data / 'val_mix'}",
           f"val_fwe_dir={data / 'val_fwe'}", *args.set]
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
    return 0 if code == 0 and finished else (code or 1)


if __name__ == "__main__":
    sys.exit(main())
