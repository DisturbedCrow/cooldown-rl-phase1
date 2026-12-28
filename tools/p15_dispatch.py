"""Phase 1.5 queue: tools/azure_dispatch.py's machinery (slots, evictions, retries, deallocation) on Phase 1.5 jobs.

    python tools/p15_dispatch.py --sha <commit> [--every 60] [--dry_run]

Differences from the Phase 1 queue, nothing else:
- jobs come from every ``configs/phase15/jobs/*.json`` (a list of job dicts, rl/pair_job.py's format plus ``wave``,
  ``task_config`` and ``gpu``), in file-name order then list order;
- state, workers and logs live in ``runs/dispatch15/`` (workers.json there: same format as Phase 1's);
- a job is done when ``results/phase15/<wave>/<name>/segment.json`` says finished; a finished run is copied from the
  VM there (the 5 small files), never overwritten;
- the checkpoint repo is not polled (it is full since 2026-12-28; rl_pod's push failure is logged and harmless).

Job names start with ``rl-p15-`` (the VM probe looks for ``rl-*`` folders; ``-s<seed>-`` gives the init's seed).
"""
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import azure_dispatch as AD  # noqa: E402

JOBS_DIR = ROOT / "configs/phase15/jobs"
RESULTS = ROOT / "results/phase15"
AD.DIR = ROOT / "runs" / "dispatch15"


def p15_jobs():
    out = {}
    for f in sorted(JOBS_DIR.glob("*.json")):
        for j in json.loads(f.read_text()):
            if not j["name"].startswith("rl-p15-") or "wave" not in j:
                raise SystemExit(f"{f}: job {j.get('name')} needs an rl-p15- name and a wave")
            if j["name"] in out:
                raise SystemExit(f"duplicate job {j['name']}")
            out[j["name"]] = j
    return out


def result_dir(name, jobs=None):
    jobs = jobs or p15_jobs()
    return RESULTS / jobs[name]["wave"] / name


def p15_done(name):
    seg = result_dir(name) / "segment.json"
    try:
        return seg.exists() and json.loads(seg.read_text()).get("finished", False)
    except json.JSONDecodeError:
        return False


def p15_fetch(ip, name, remote_dir):
    dest = result_dir(name)
    if (dest / "segment.json").exists():
        return True
    tmp = AD.DIR / "fetch" / name
    tmp.mkdir(parents=True, exist_ok=True)
    srcs = [f"crl@{ip}:{remote_dir}/{f}" for f in AD.SMALL]
    subprocess.run(["scp", "-q", "-i", AD.KEY, "-o", "ConnectTimeout=15", *srcs, str(tmp)], capture_output=True,
                   text=True, timeout=180)
    if not (tmp / "segment.json").exists() or not json.loads((tmp / "segment.json").read_text()).get("finished"):
        return False
    dest.mkdir(parents=True, exist_ok=True)
    for f in AD.SMALL:
        if (tmp / f).exists():
            (dest / f).write_bytes((tmp / f).read_bytes())
    return True


class NoHub:
    def __init__(self, *a, **k):
        self.finished = set()

    def refresh(self, names):
        return self.finished


def install():
    AD.all_jobs = p15_jobs
    AD.done_in_repo = p15_done
    AD.fetch_finished = p15_fetch
    AD.Hub = NoHub


if __name__ == "__main__":
    install()
    AD.main()
