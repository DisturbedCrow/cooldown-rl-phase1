"""Pull pod M's results from the checkpoint repo into results/ and print one status line (laptop side).

    python tools/pull_pod_m.py [--hub_repo vivek008g/cooldown-rl-phase1-ckpts] [--every 600]

Copies runs/measure-pod/<name>/{measure.json, stdout.log} to results/stage3/measure-pod/<name>/ once the
measure.json says finished (a finished result is never overwritten), and the pod log folder runs/pod-measure/ to
results/stage3/pod-measure/ (logs only grow). Alerts: no Hub commit for 30 minutes; GPU utilisation under 70% over
the last 10 gpu.csv rows; disk over 80%.
"""
import argparse
import csv
import io
import json
from pathlib import Path
import shutil
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
DEST = ROOT / "results/stage3/measure-pod"
POD_DEST = ROOT / "results/stage3/pod-measure"


def once(store):
    from train.hub_store import pull
    names = sorted({p.split("/")[2] for p in store.list("runs/measure-pod")})
    new = []
    with tempfile.TemporaryDirectory() as tmp:
        for name in names:
            if (DEST / name / "measure.json").exists():
                continue
            got = pull(store, f"measure-pod/{name}", Path(tmp) / name)
            m = Path(tmp) / name / "measure.json"
            if m.exists() and json.loads(m.read_text())["meta"].get("finished"):
                (DEST / name).mkdir(parents=True, exist_ok=True)
                for f in got:
                    shutil.copy(f, DEST / name / f.name)
                new.append(name)
        pull(store, "pod-measure", POD_DEST)
    alerts = []
    summary = POD_DEST / "measure_pod.json"
    steps = json.loads(summary.read_text())["steps"] if summary.exists() else []
    gpu = POD_DEST / "gpu.csv"
    if gpu.exists():
        rows = [r for r in csv.reader(io.StringIO(gpu.read_text())) if r and r[0][:1].isdigit()][-10:]
        util = [float(r[1].strip().split()[0]) for r in rows if len(r) > 1 and r[1].strip()[:1].isdigit()]
        if util and sum(util) / len(util) < 70:
            alerts.append(f"GPU utilisation {sum(util) / len(util):.0f}% over the last {len(util)} samples")
    disk = POD_DEST / "disk.csv"
    if disk.exists():
        last = disk.read_text().strip().splitlines()[-1].split(",")
        if last[0].isdigit() and float(last[1]) / float(last[2]) > 0.8:
            alerts.append(f"disk {float(last[1]):.1f}/{float(last[2]):.1f} GB")
    try:
        commits = store.api.list_repo_commits(store.repo, repo_type="model")
        age = time.time() - commits[0].created_at.timestamp()
        if age > 1800:
            alerts.append(f"no Hub commit for {age / 60:.0f} min")
    except Exception:
        pass
    done = [s["name"] for s in steps if s.get("returncode") == 0]
    failed = [s["name"] for s in steps if s.get("returncode") not in (0, None)]
    skipped = [s["name"] for s in steps if s.get("skipped")]
    return {"time": time.strftime("%H:%M:%S"), "new": new, "done": len(done), "failed": failed,
            "skipped": skipped, "last": steps[-1] if steps else None, "alerts": alerts}


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--hub_repo", default="vivek008g/cooldown-rl-phase1-ckpts")
    p.add_argument("--every", type=float, default=0, help="seconds between pulls; 0 = once")
    args = p.parse_args(argv)
    from train.hub_store import open_store
    store = open_store(args.hub_repo, private=True)
    while True:
        try:
            print(json.dumps(once(store)), flush=True)
        except Exception as exc:
            print(json.dumps({"time": time.strftime("%H:%M:%S"), "error": f"{type(exc).__name__}: {exc}"[:300]}),
                  flush=True)
        if not args.every:
            return
        time.sleep(args.every)


if __name__ == "__main__":
    main()
