"""Copy RL checkpoints that only an Azure ML lane kept (workspace blob store) to the public checkpoint repo.

    python tools/p15_blob_to_hub.py --lane aml1 --run rl-p15-w3a-n-s1-C-lr1e-4 [--steps 300] [--with_state]

Through this machine, with the signed-in az CLI (no new credential): each checkpoint folder
p15/<lane>/rl/<run>/checkpoints/step_NNNNNN is downloaded (without trainer_state.pt unless --with_state), checked
(model.safetensors size as listed), uploaded to runs/<run>/checkpoints/step_NNNNNN in one commit, and deleted
locally. A folder already on the Hub with the same model.safetensors size is skipped. Default: every step whose
folder holds a model.safetensors.
"""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

HUB = "vivek008g/cooldown-rl-phase1-ckpts"
RG, WS = "rg-cooldown-rl-scus", "cooldown-p15-ws"


def az(*args):
    r = subprocess.run(["az", *args], capture_output=True, text=True, timeout=1800)
    if r.returncode:
        raise SystemExit(f"az {' '.join(args[:4])}: {r.stderr[-300:]}")
    return r.stdout


def store():
    acc = az("ml", "workspace", "show", "-n", WS, "-g", RG, "--query", "storage_account", "-o", "tsv").strip().split("/")[-1]
    con = az("ml", "datastore", "show", "-n", "workspaceblobstore", "-g", RG, "-w", WS, "--query", "container_name",
             "-o", "tsv").strip()
    return acc, con


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--lane", required=True)
    p.add_argument("--run", required=True)
    p.add_argument("--steps", type=int, nargs="*")
    p.add_argument("--with_state", action="store_true")
    a = p.parse_args(argv)
    from huggingface_hub import HfApi
    api = HfApi()
    acc, con = store()
    blobs = json.loads(az("storage", "blob", "list", "--account-name", acc, "--container-name", con, "--auth-mode", "key",
                          "--prefix", f"p15/{a.lane}/rl/{a.run}/checkpoints/", "--query",
                          "[].{n:name,s:properties.contentLength}", "-o", "json"))
    by_step = {}
    for b in blobs:
        parts = b["n"].split("/")
        if len(parts) < 7 or not parts[5].startswith("step_") or not parts[6]:
            continue
        by_step.setdefault(parts[5], []).append(b)
    try:
        remote = {f.path: f.size for f in api.list_repo_tree(HUB, path_in_repo=f"runs/{a.run}", recursive=True)
                  if hasattr(f, "size")}
    except Exception:  # the run has no folder on the Hub yet
        remote = {}
    done = []
    for step, files in sorted(by_step.items()):
        if a.steps and int(step[5:]) not in a.steps:
            continue
        model = [b for b in files if b["n"].endswith("/model.safetensors")]
        if not model:
            continue
        target = f"runs/{a.run}/checkpoints/{step}"
        if remote.get(f"{target}/model.safetensors") == model[0]["s"]:
            print(json.dumps({"skip": target, "why": "on the Hub with the same size"}), flush=True)
            continue
        tmp = Path(tempfile.mkdtemp(prefix="blob2hub-", dir=str(Path.home() / ".cache")))
        try:
            for b in files:
                name = b["n"].split("/")[-1]
                if name == "trainer_state.pt" and not a.with_state:
                    continue
                az("storage", "blob", "download", "--account-name", acc, "--container-name", con, "--auth-mode", "key",
                   "--name", b["n"], "--file", str(tmp / name), "--overwrite", "-o", "none")
                if (tmp / name).stat().st_size != b["s"]:
                    raise SystemExit(f"{b['n']}: size {(tmp / name).stat().st_size} != {b['s']}")
            api.upload_folder(repo_id=HUB, folder_path=str(tmp), path_in_repo=target,
                              commit_message=f"{target} from Azure ML lane {a.lane} (blob store copy)")
            done.append(target)
            print(json.dumps({"uploaded": target, "files": sorted(x.name for x in tmp.iterdir())}), flush=True)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    print(json.dumps({"run": a.run, "uploaded": done}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
