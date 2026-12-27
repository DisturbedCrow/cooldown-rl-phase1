"""Watch the Kaggle q-lanes (configs/stage4/kaggle_q_plan.json) beside the Azure dispatcher.

    python tools/kaggle_q.py --release_at 02:50 [--every 300]

Every round, per kernel:
- QUEUED after --release_at (IST): the kernel is deleted (it has no outputs while queued) and its jobs leave
  runs/dispatch/held_jobs.json, so tools/azure_dispatch.py runs them.
- COMPLETE / ERROR / CANCEL*: its small files (json, jsonl, csv, log) are downloaded to runs/kaggle-q/<user>-<slug>/;
  every run folder whose segment.json says finished is copied to results/stage4/<wave2|kl>/<name>/ (never overwriting),
  and all its jobs leave the held list: finished ones are done in the repo, the others go back to the Azure queue.
  (Making a finished kernel public is a separate step: kaggle_harness/push_job.py --no-run.)
- RUNNING: nothing (its jobs stay held).
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
HELD = ROOT / "runs/dispatch/held_jobs.json"
PLAN = ROOT / "configs/stage4/kaggle_q_plan.json"
SMALL = r".*\.(json|jsonl|csv|log|txt)$"
COPY = ("config.json", "segment.json", "eval.jsonl", "steps.jsonl", "rollouts.jsonl")


def ist_now():
    return time.strftime("%H:%M", time.gmtime(time.time() + 5.5 * 3600))


def kaggle(acct, *args):
    sys.path.insert(0, str(ROOT / "kaggle_harness"))
    from push_job import account
    env = {**os.environ, "KAGGLE_API_TOKEN": account(acct)["token"]}
    r = subprocess.run([sys.executable, "-m", "kaggle", *args], env=env, capture_output=True, text=True,
                       cwd=ROOT / "kaggle_harness")
    return [l for l in (r.stdout + r.stderr).splitlines() if "outdated" not in l and "KGAT" not in l]


def status(acct, ref):
    out = kaggle(acct, "kernels", "status", ref)
    line = out[-1] if out else ""
    return line.split('"')[-2].replace("KernelWorkerStatus.", "") if '"' in line else (line[-80:] or "?")


def unhold(names):
    held = set(json.loads(HELD.read_text())) if HELD.exists() else set()
    HELD.write_text(json.dumps(sorted(held - set(names))))


def collect(acct, ref):
    dest = ROOT / "runs/kaggle-q" / ref.replace("/", "-")
    dest.mkdir(parents=True, exist_ok=True)
    kaggle(acct, "kernels", "output", ref, "-p", str(dest), "--force", "-q", "--file-pattern", SMALL)
    copied = []
    for seg in dest.rglob("segment.json"):
        run = seg.parent
        if not json.loads(seg.read_text()).get("finished"):
            continue
        name = run.name
        target = ROOT / "results/stage4" / ("kl" if name.startswith("rl-kl-") else "wave2") / name
        if (target / "segment.json").exists():
            continue
        target.mkdir(parents=True, exist_ok=True)
        for f in COPY:
            if (run / f).exists():
                shutil.copy2(run / f, target / f)
        copied.append(name)
    return copied


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--release_at", required=True, help="IST HH:MM after which a still-QUEUED kernel is deleted")
    p.add_argument("--every", type=float, default=300)
    args = p.parse_args(argv)
    plan = json.loads(PLAN.read_text())["kernels"]
    state_path = ROOT / "runs/kaggle-q/state.json"
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state = json.loads(state_path.read_text()) if state_path.exists() else {}
    while True:
        report = {"t": ist_now()}
        for k in plan:
            ref = f"{k['user']}/{k['slug']}"
            names = [j["name"] for j in k["jobs"]]
            if state.get(ref, {}).get("closed"):
                report[ref] = state[ref]["closed"]
                continue
            s = status(k["account"], ref)
            report[ref] = s
            stolen_file = ROOT / "runs/dispatch/stolen.json"
            stolen = set(json.loads(stolen_file.read_text())) if stolen_file.exists() else set()
            if s == "QUEUED" and (ist_now() >= args.release_at or stolen & set(names)):
                out = kaggle(k["account"], "kernels", "delete", "-y", ref)
                unhold(names)
                state[ref] = {"closed": f"deleted while queued at {ist_now()} ({out[-1][:60] if out else ''}); jobs released"}
            elif s in ("COMPLETE", "ERROR") or s.startswith("CANCEL"):
                copied = collect(k["account"], ref)
                unhold(names)
                state[ref] = {"closed": f"{s} at {ist_now()}; finished and copied: {copied}; others released",
                              "copied": copied}
        state_path.write_text(json.dumps(state, indent=1))
        running = [j["name"] for k in plan if report.get(f"{k['user']}/{k['slug']}") == "RUNNING" for j in k["jobs"]]
        (ROOT / "runs/dispatch/kaggle_running.json").write_text(json.dumps(running))  # never taken back by Azure
        print(json.dumps(report), flush=True)
        if all(state.get(f"{k['user']}/{k['slug']}", {}).get("closed") for k in plan):
            return
        time.sleep(args.every)


if __name__ == "__main__":
    main()
