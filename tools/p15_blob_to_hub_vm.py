"""Copy RL checkpoints that only an Azure ML lane kept (workspace blob store) to the public checkpoint repo, from an
Azure VM next to the blob store (W8; the human's yes on 2026-12-30 to a short-lived read-only SAS).

    python tools/p15_blob_to_hub_vm.py --manifest m.json --sas_file ~/.p15_sas --work ~/blob2hub

The manifest (built on the laptop with the signed-in az CLI: account, container, and per checkpoint folder its blobs
and their listed sizes) says what to copy. Every file is downloaded over HTTPS with the container SAS read from
--sas_file (never printed or logged), its size checked against the listing, and each run's folders are uploaded to
runs/<run>/checkpoints/<step> in one commit, then deleted locally. A folder already on the Hub with the same
model.safetensors size is skipped. trainer_state.pt is not in the manifest (as in tools/p15_blob_to_hub.py).
One JSON line per run on stdout.
"""
import argparse
import json
from pathlib import Path
import shutil
import time
import urllib.parse
import urllib.request

HUB = "vivek008g/cooldown-rl-phase1-ckpts"


def fetch(url, out, size):
    """Download url to out; True when the file has the listed size. Errors are reported by type only (the URL holds
    the SAS)."""
    err = None
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=900) as r, open(out, "wb") as w:
                shutil.copyfileobj(r, w, 1 << 22)
            if out.stat().st_size == size:
                return True, None
            err = f"size {out.stat().st_size} != {size}"
        except Exception as exc:  # noqa: BLE001
            err = type(exc).__name__ + (f" {exc.code}" if hasattr(exc, "code") else "")
        time.sleep(15 * (attempt + 1))
    return False, err


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--manifest", required=True)
    p.add_argument("--sas_file", required=True)
    p.add_argument("--work", required=True)
    a = p.parse_args(argv)
    from huggingface_hub import HfApi
    api = HfApi()
    m = json.loads(Path(a.manifest).expanduser().read_text())
    sas = Path(a.sas_file).expanduser().read_text().strip().lstrip("?")
    base = f"https://{m['account']}.blob.core.windows.net/{m['container']}/"
    work = Path(a.work).expanduser()
    by_run = {}
    for it in m["items"]:
        by_run.setdefault(it["run"], []).append(it)
    for run, items in by_run.items():
        t0 = time.time()
        try:
            remote = {f.path: f.size for f in api.list_repo_tree(HUB, path_in_repo=f"runs/{run}", recursive=True)
                      if hasattr(f, "size")}
        except Exception:  # noqa: BLE001  (no folder on the Hub yet)
            remote = {}
        dest = work / run
        shutil.rmtree(dest, ignore_errors=True)
        got, skipped, failed, nbytes = [], [], [], 0
        for it in items:
            ms = [f for f in it["files"] if f["file"] == "model.safetensors"]
            if ms and remote.get(f"runs/{run}/checkpoints/{it['step']}/model.safetensors") == ms[0]["size"]:
                skipped.append(it["step"])
                continue
            ok_all = True
            for f in it["files"]:
                if f["file"] == ".synced":
                    continue
                out = dest / "checkpoints" / it["step"] / f["file"]
                out.parent.mkdir(parents=True, exist_ok=True)
                ok, err = fetch(base + urllib.parse.quote(f["blob"]) + "?" + sas, out, f["size"])
                if not ok:
                    failed.append({"step": it["step"], "file": f["file"], "error": err})
                    ok_all = False
                    break
                nbytes += f["size"]
            if ok_all:
                got.append(it["step"])
            else:
                shutil.rmtree(dest / "checkpoints" / it["step"], ignore_errors=True)
        rec = {"run": run, "copied": got, "skipped_on_hub": skipped, "failed": failed, "gb": round(nbytes / 1e9, 2)}
        if got:
            for attempt in range(4):
                try:
                    api.upload_folder(folder_path=str(dest / "checkpoints"), path_in_repo=f"runs/{run}/checkpoints",
                                      repo_id=HUB, commit_message=f"{run}: checkpoints {', '.join(got)} from the Azure ML blob store")
                    rec["uploaded"] = True
                    break
                except Exception as exc:  # noqa: BLE001
                    rec["upload_error"] = type(exc).__name__ + ": " + str(exc)[:160]
                    time.sleep(60 * (attempt + 1))
        shutil.rmtree(dest, ignore_errors=True)
        rec["seconds"] = round(time.time() - t0)
        print(json.dumps(rec), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
