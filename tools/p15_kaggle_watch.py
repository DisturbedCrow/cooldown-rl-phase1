"""Watch the Phase 1.5 Kaggle lanes (configs/phase15/kaggle_plan.json) beside tools/p15_dispatch.py.

    python tools/p15_kaggle_watch.py --release_at 03:00 [--every 300]

Per kernel, every round: QUEUED at/after --release_at (IST) -> deleted (no outputs while queued) and its jobs go back
to the Azure queue; COMPLETE/ERROR/CANCEL -> its small files are downloaded to runs/kaggle15/<user>-<slug>/, every
finished run is copied to results/phase15/<wave>/<name>/ (wave = the name's w3a/w3b/... part; never overwriting) and
all its jobs leave the hold lists (unfinished ones then run on Azure); RUNNING -> its jobs stay held.
"""
import argparse
import json
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import kaggle_q as Q  # noqa: E402

PLAN = ROOT / "configs/phase15/kaggle_plan.json"
D15 = ROOT / "runs/dispatch15"
OUT = ROOT / "runs/kaggle15"


def wave_of(name):
    return name.split("-")[2]  # rl-p15-<wave>-...


def unhold(names):
    for f in ("held_jobs.json", "kaggle_running.json"):
        p = D15 / f
        held = set(json.loads(p.read_text())) if p.exists() else set()
        p.write_text(json.dumps(sorted(held - set(names))))


def collect(acct, ref):
    dest = OUT / ref.replace("/", "-")
    dest.mkdir(parents=True, exist_ok=True)
    Q.kaggle(acct, "kernels", "output", ref, "-p", str(dest), "--force", "-q", "--file-pattern", Q.SMALL)
    copied = []
    for seg in dest.rglob("segment.json"):
        run = seg.parent
        if not run.name.startswith("rl-p15-") or not json.loads(seg.read_text()).get("finished"):
            continue
        target = ROOT / "results/phase15" / wave_of(run.name) / run.name
        if (target / "segment.json").exists():
            continue
        target.mkdir(parents=True, exist_ok=True)
        for f in Q.COPY:
            if (run / f).exists():
                shutil.copy2(run / f, target / f)
        (target / "where.json").write_text(json.dumps({"gpu": "Kaggle T4", "kernel": ref}) + "\n")
        copied.append(run.name)
    import colab_collect  # lanes run by tools/p15_two_lanes.py print @@RESULT lines into the kernel log
    for log in dest.rglob("*.log"):
        written, _ = colab_collect.collect(log.read_text(errors="replace"), account=f"kaggle:{ref}")
        copied += written
    return copied


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--release_at", required=True)
    p.add_argument("--every", type=float, default=300)
    p.add_argument("--plan", default=str(PLAN))
    args = p.parse_args(argv)
    plan = json.loads(Path(args.plan).read_text())["kernels"]
    state_path = OUT / f"state-{Path(args.plan).stem}.json"
    OUT.mkdir(parents=True, exist_ok=True)
    state = json.loads(state_path.read_text()) if state_path.exists() else {}
    while True:
        report = {"t": Q.ist_now()}
        for k in plan:
            ref = f"{k['user']}/{k['slug']}"
            names = [j["name"] for j in k["jobs"]]
            if state.get(ref, {}).get("closed"):
                report[ref] = state[ref]["closed"]
                continue
            s = Q.status(k["account"], ref)
            report[ref] = s
            if s == "QUEUED" and Q.ist_now() >= args.release_at:
                out = Q.kaggle(k["account"], "kernels", "delete", "-y", ref)
                unhold(names)
                state[ref] = {"closed": f"deleted while queued at {Q.ist_now()} ({out[-1][:60] if out else ''}); released"}
            elif s in ("COMPLETE", "ERROR") or s.startswith("CANCEL"):
                copied = collect(k["account"], ref)
                unhold(names)
                state[ref] = {"closed": f"{s} at {Q.ist_now()}; copied {copied}; others released", "copied": copied}
        state_path.write_text(json.dumps(state, indent=1))
        print(json.dumps(report), flush=True)
        if all(state.get(f"{k['user']}/{k['slug']}", {}).get("closed") for k in plan):
            return
        time.sleep(args.every)


if __name__ == "__main__":
    main()
