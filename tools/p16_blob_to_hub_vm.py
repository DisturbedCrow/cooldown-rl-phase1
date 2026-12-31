"""Phase 1.6 (A36), ON an Azure VM: copy finished Azure ML Part 3 runs from the blob store to the Hub (runs/<run>/).

    python tools/p16_blob_to_hub_vm.py --manifest m.json --sas_file ~/.p16_sas --work ~/p16blob

Every blob of a run (logs and every boundary checkpoint with trainer_state.pt; init_hf left out) is downloaded over
HTTPS with the read-only container SAS read from --sas_file (never printed or logged), its size checked against the
listing, and the run is uploaded in one commit to runs/<run>/; then deleted locally. One JSON line per run.
"""
import argparse
import json
from pathlib import Path
import shutil
import sys
import urllib.parse

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p15_blob_to_hub_vm import fetch  # noqa: E402  (size-checked download; errors reported by type only)

HUB = "vivek008g/cooldown-rl-phase1-ckpts"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--manifest", required=True)
    p.add_argument("--sas_file", required=True)
    p.add_argument("--work", required=True)
    a = p.parse_args(argv)
    from huggingface_hub import HfApi
    m = json.loads(Path(a.manifest).read_text())
    sas = Path(a.sas_file).expanduser().read_text().strip()
    base = f"https://{m['account']}.blob.core.windows.net/{m['container']}/"
    api = HfApi()
    for r in m["runs"]:
        work = Path(a.work).expanduser() / r["run"]
        shutil.rmtree(work, ignore_errors=True)
        ok, total, err = True, 0, None
        for b in r["blobs"]:
            rel = b["n"][len(r["prefix"]):]
            dest = work / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            got, err = fetch(base + urllib.parse.quote(b["n"]) + "?" + sas, dest, b["s"])
            if not got:
                ok = False
                break
            total += b["s"]
        if ok:
            api.upload_folder(repo_id=HUB, folder_path=str(work), path_in_repo=f"runs/{r['run']}",
                              commit_message=f"Phase 1.6 Part 3 {r['run']} (Azure ML lane {r['lane']}, A36)")
        print(json.dumps({"run": r["run"], "ok": ok, "error": err, "files": len(r["blobs"]), "bytes": total}), flush=True)
        shutil.rmtree(work, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
