"""Phase 1.6 (A36): manifest of the Azure ML Part 3 runs that are finished in the blob store and not yet on the Hub.

    python tools/p16_blob_manifest.py --out runs/aml16/blob_manifest.json

Lanes: runs/aml15/lanes.json entries named p16*; per run p15/<lane>/rl/<run>/: segment.json must say finished (read
with the signed-in az CLI, no new credential); then every blob of the run except init_hf/ and the .synced markers, with
its size. Runs whose segment.json is already finished on the Hub are left out.
"""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
RG, WS = "rg-cooldown-rl-scus", "cooldown-p15-ws"
HUB = "vivek008g/cooldown-rl-phase1-ckpts"


def az(*a, timeout=600):
    r = subprocess.run(["az", *a], capture_output=True, text=True, timeout=timeout)
    return r.returncode, r.stdout


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    from huggingface_hub import hf_hub_download
    _, out = az("ml", "workspace", "show", "-n", WS, "-g", RG, "--query", "storage_account", "-o", "tsv")
    account = out.strip().split("/")[-1]
    _, out = az("ml", "datastore", "show", "-n", "workspaceblobstore", "-g", RG, "-w", WS, "--query", "container_name",
                "-o", "tsv")
    container = out.strip()
    lanes = json.loads((ROOT / "runs/aml15/lanes.json").read_text())
    runs = []
    for lane, st in lanes.items():
        if not lane.startswith("p16"):
            continue
        for name in st["jobs"]:
            try:
                seg = json.loads(Path(hf_hub_download(HUB, f"runs/{name}/segment.json", force_download=True)).read_text())
                if seg.get("finished"):
                    continue
            except Exception:
                pass
            with tempfile.TemporaryDirectory() as tmp:
                code, _ = az("storage", "blob", "download", "--account-name", account, "--container-name", container,
                             "--auth-mode", "key", "--name", f"p15/{lane}/rl/{name}/segment.json", "--file",
                             f"{tmp}/s.json", "-o", "none")
                if code != 0 or not json.loads(Path(f"{tmp}/s.json").read_text()).get("finished"):
                    continue
            code, out = az("storage", "blob", "list", "--account-name", account, "--container-name", container,
                           "--auth-mode", "key", "--prefix", f"p15/{lane}/rl/{name}/", "--num-results", "5000",
                           "--query", "[].{n:name,s:properties.contentLength}", "-o", "json")
            blobs = [b for b in json.loads(out) if "/init_hf/" not in b["n"] and not b["n"].endswith(".synced")
                     and b["s"]]
            runs.append({"run": name, "lane": lane, "prefix": f"p15/{lane}/rl/{name}/", "blobs": blobs})
    m = {"account": account, "container": container, "runs": runs}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(m, indent=1) + "\n")
    print(json.dumps({"runs": [r["run"] for r in runs], "files": sum(len(r["blobs"]) for r in runs)}))


if __name__ == "__main__":
    main()
