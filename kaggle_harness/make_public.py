"""Make finished kernels public without re-running them.

Pushes a quick-save version (`kaggle kernels push --no-run`) of the rendered
kernel folder with is_private set to false. Kaggle then starts only a short CPU
render session; the notebook page keeps showing the last run's outputs, and
kernels that attach it as an input still mount that run's output (checked on
2026-12-26 with cooldown-phase1-input-after-quicksave). Use only on kernels whose
run has finished.

    python kaggle_harness/make_public.py --account first runs/kernels/vivekgupta008/<slug> ...
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from push_job import account


def publish(folder, item):
    folder = Path(folder)
    meta = json.loads((folder / "kernel-metadata.json").read_text())
    if not meta["id"].startswith(item["username"] + "/"):
        return f"SKIP {meta['id']}: not owned by {item['username']}"
    with tempfile.TemporaryDirectory() as tmp:
        dst = Path(tmp) / folder.name
        shutil.copytree(folder, dst)
        meta["is_private"] = False
        meta.pop("id_no", None)
        (dst / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
        r = subprocess.run([sys.executable, "-m", "kaggle", "kernels", "push", "-p", str(dst), "--no-run"],
                           env={**os.environ, "KAGGLE_API_TOKEN": item["token"]}, capture_output=True, text=True)
    out = " ".join(l for l in (r.stdout + r.stderr).splitlines() if "outdated" not in l)
    return f"{meta['id']} -> {out[:200]}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--account", required=True)
    p.add_argument("folders", nargs="+")
    args = p.parse_args()
    item = account(args.account)
    for folder in args.folders:
        print(publish(folder, item), flush=True)


if __name__ == "__main__":
    main()
