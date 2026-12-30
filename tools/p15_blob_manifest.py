"""Manifest for tools/p15_blob_to_hub_vm.py: the checkpoint folders that only the Azure ML blob store holds.

    python tools/p15_blob_manifest.py --out runs/blob2hub/manifest.json                 # every blob-only run in HUB's inventory
    python tools/p15_blob_manifest.py --out m.json --runs rl-p15-w6m-n-s0-C-lr7e-6:aml54 ...

Lists p15/<lane>/rl/<run>/checkpoints/ with the signed-in az CLI (no new credential), drops trainer_state.pt, and
leaves out folders already on the Hub with the same model.safetensors size.
"""
import argparse
import json
from pathlib import Path
import re
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p15_blob_to_hub as T  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def retry(fn, *a):
    for i in range(5):
        try:
            return fn(*a)
        except SystemExit as exc:
            print("retry", i, str(exc)[:80], file=sys.stderr, flush=True)
            time.sleep(10)
    raise SystemExit("az failed 5 times")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out", required=True)
    p.add_argument("--runs", nargs="*", help="run:lane pairs (default: every blob-only run in results/phase15/hub_inventory.json)")
    a = p.parse_args(argv)
    from huggingface_hub import HfApi
    if a.runs:
        runs = [tuple(x.split(":")) for x in a.runs]
    else:
        inv = json.loads((ROOT / "results/phase15/hub_inventory.json").read_text())
        runs = [(r["run"], re.search(r"\((aml\d+)\)", r["where"]).group(1)) for r in inv if "blob" in r["where"].lower()]
    acc, con = retry(T.store)
    remote = {f.path: f.size for f in HfApi().list_repo_tree(T.HUB, path_in_repo="runs", recursive=True)
              if hasattr(f, "size") and f.path.endswith("model.safetensors")}
    items, skip, total = [], 0, 0
    for run, lane in runs:
        blobs = json.loads(retry(T.az, "storage", "blob", "list", "--account-name", acc, "--container-name", con,
                                 "--auth-mode", "key", "--prefix", f"p15/{lane}/rl/{run}/checkpoints/",
                                 "--query", "[].{n:name,s:properties.contentLength}", "-o", "json"))
        by = {}
        for b in blobs:
            parts = b["n"].split("/")
            if len(parts) < 7 or not parts[5].startswith("step_") or not parts[6] or parts[6] == "trainer_state.pt":
                continue
            by.setdefault(parts[5], []).append({"blob": b["n"], "file": "/".join(parts[6:]), "size": b["s"]})
        for step, files in sorted(by.items()):
            ms = [f for f in files if f["file"] == "model.safetensors"]
            if not ms:
                continue
            if remote.get(f"runs/{run}/checkpoints/{step}/model.safetensors") == ms[0]["size"]:
                skip += 1
                continue
            n = sum(f["size"] for f in files)
            total += n
            items.append({"run": run, "lane": lane, "step": step, "files": files, "bytes": n})
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({"account": acc, "container": con, "items": items}, indent=1) + "\n")
    print(json.dumps({"runs": len(runs), "folders": len(items), "already_on_hub": skip, "gb": round(total / 1e9, 1)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
