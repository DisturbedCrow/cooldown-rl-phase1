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

Two job kinds. ``rl`` (default): Phase 1's train.rl_pod path, unchanged. ``cmd``: ``{"kind": "cmd", "script":
"tools/x.py", "args": [...]}`` runs ``python <script> <args> --out ~/p15/<name>`` in the slot (with ~/.p15_env
sourced when present: secrets stay on the VM), then writes ``~/p15/<name>/DONE`` = its return code. A cmd job is
finished when DONE says 0; its small files (json, jsonl, csv, log, txt, md) are copied to
``results/phase15/<wave>/<name>/``; a non-zero DONE is a failed attempt (re-queued, at most 3).
"""
import json
from pathlib import Path
import shutil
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
            if not j["name"].startswith(("rl-p15-", "p15-")) or "wave" not in j:
                raise SystemExit(f"{f}: job {j.get('name')} needs an rl-p15- name and a wave")
            if j["name"] in out:
                raise SystemExit(f"duplicate job {j['name']}")
            out[j["name"]] = j
    return out


def result_dir(name, jobs=None):
    jobs = jobs or p15_jobs()
    return RESULTS / jobs[name]["wave"] / name


def p15_done(name):
    if (result_dir(name) / "r1_stop.json").exists():  # stopped at its set's saturation step (PREREG A9.2)
        return True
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
    srcs = [f"crl@{ip}:{remote_dir}/{f}" for f in AD.SMALL + ("loss.json",)]  # loss.json: W5's on-run forgetting
    subprocess.run(["scp", "-q", "-i", AD.KEY, "-o", "ConnectTimeout=15", *srcs, str(tmp)], capture_output=True,
                   text=True, timeout=180)
    if not (tmp / "segment.json").exists() or not json.loads((tmp / "segment.json").read_text()).get("finished"):
        return False
    dest.mkdir(parents=True, exist_ok=True)
    for f in AD.SMALL + ("loss.json",):
        if (tmp / f).exists():
            (dest / f).write_bytes((tmp / f).read_bytes())
    return True


CMD_SLOT = r'''#!/usr/bin/env bash
# Phase 1.5 slot (tools/p15_dispatch.py): a cmd job runs its script; an rl job runs Phase 1's slot body unchanged.
K="$1"; D=~/dispatch; J=$D/slot$K.job
kind=$(python3 -c "import json;print(json.load(open('$J')).get('kind','rl'))")
if [ "$kind" = "cmd" ]; then
  name=$(python3 -c "import json;print(json.load(open('$J'))['name'])")
  script=$(python3 -c "import json;print(json.load(open('$J'))['script'])")
  args=$(python3 -c "import json,shlex;print(' '.join(shlex.quote(a) for a in json.load(open('$J')).get('args',[])))")
  py=$(python3 -c "import json,os;print(os.path.expanduser(json.load(open('$J')).get('python','python')))")
  cd ~/code-rl && . ~/venv/bin/activate
  [ -f ~/.p15_env ] && . ~/.p15_env
  export PYTHONPATH=~/code-rl HF_HUB_DISABLE_PROGRESS_BARS=1
  mkdir -p ~/p15/$name; rm -f ~/p15/$name/DONE
  echo "SLOT_START $K $name $(date -u +%FT%TZ)"
  eval "$py" "$script" $args --out ~/p15/$name >> ~/p15/$name/job.log 2>&1
  rc=$?
  echo $rc > ~/p15/$name/DONE
  echo "$name $rc $(date -u +%FT%TZ)" > $D/slot$K.rc
  echo "SLOT_END $K $name rc=$rc $(date -u +%FT%TZ)"
  exit 0
fi
'''

CMD_PROBE = '''
for done in Path("p15").glob("*/DONE"):
    try:
        if done.read_text().strip() == "0":
            finished[done.parent.name] = str(done.parent.resolve())
    except Exception:
        pass
'''


def p15_slot_sh():
    """CMD_SLOT, then Phase 1's slot body (from its first line after the shebang/comment) for rl jobs."""
    body = AD.SLOT_SH.split("\n", 2)[2]
    return CMD_SLOT + body


def p15_probe():
    marker = 'print(json.dumps({"fixed"'
    assert AD.PROBE.count(marker) == 1
    return AD.PROBE.replace(marker, CMD_PROBE.strip("\n") + "\n" + marker)


def p15_fetch_any(ip, name, remote_dir):
    jobs = p15_jobs()
    if jobs.get(name, {}).get("kind", "rl") != "cmd":
        return p15_fetch(ip, name, remote_dir)
    dest = result_dir(name, jobs)
    if (dest / "DONE").exists():
        return True
    tmp = AD.DIR / "fetch" / name
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True, exist_ok=True)
    pack = (f"cd {remote_dir} && find . -type f \\( -name '*.json' -o -name '*.jsonl' -o -name '*.csv' -o -name '*.log' "
            f"-o -name '*.txt' -o -name '*.md' -o -name DONE \\) -size -20M -print0 | tar czf - --null -T -")
    r = subprocess.run(["ssh", "-i", AD.KEY, "-o", "ConnectTimeout=15", f"crl@{ip}", pack], capture_output=True,
                       timeout=600)
    if r.returncode != 0:
        return False
    subprocess.run(["tar", "xzf", "-", "-C", str(tmp)], input=r.stdout, check=True)
    if not (tmp / "DONE").exists() or (tmp / "DONE").read_text().strip() != "0":
        return False
    shutil.rmtree(dest, ignore_errors=True)
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(tmp), str(dest))
    return True


def p15_done_any(name):
    jobs = p15_jobs()
    if jobs.get(name, {}).get("kind", "rl") == "cmd":
        done = result_dir(name, jobs) / "DONE"
        return done.exists() and done.read_text().strip() == "0"
    return p15_done(name)


def p15_prepare_worker(ip, sha):
    """Like Phase 1's, but the slot script is ~/slot15.sh, replaced atomically (a running bash reads its script as it
    goes, so overwriting ~/slot.sh in place under a live Phase 1 slot would corrupt it)."""
    cmd = (f"mkdir -p ~/dispatch ~/p15; [ -d ~/code-rl ] || git clone -q https://github.com/DisturbedCrow/cooldown-rl-phase1 "
           f"~/code-rl; cd ~/code-rl && git fetch -q && git checkout -q {sha} && cat > ~/slot15.sh.tmp && "
           f"mv ~/slot15.sh.tmp ~/slot15.sh && echo ready")
    code, out, err = AD.ssh(ip, cmd, timeout=180, stdin=AD.SLOT_SH)
    return code == 0 and "ready" in out


def p15_start(ip, k, job, gpu):
    """Start a job in slot k; refused when it became done or held after the round's own checks (a Kaggle kernel's
    results land and its holds lift between them: 08:28 on 2026-12-29 started three duplicates of finished W2 runs)."""
    import base64
    held = AD.DIR / "held_jobs.json"
    if p15_done_any(job["name"]) or (held.exists() and job["name"] in json.loads(held.read_text())):
        AD.log("start skipped: the job is done or held since this round's checks", job=job["name"])
        return False
    job = AD.for_gpu(job, gpu) if job.get("kind", "rl") == "rl" else {k2: v for k2, v in job.items() if k2 != "gpu"}
    job.setdefault("work", f"/home/crl/prerl-d{k}" if gpu == "A100" else "/home/crl/prerl")
    b64 = base64.b64encode(json.dumps(job).encode()).decode()
    cmd = (f"mkdir -p ~/dispatch; rm -f ~/dispatch/slot{k}.rc; echo {b64} | base64 -d > ~/dispatch/slot{k}.job; "
           f"setsid nohup bash ~/slot15.sh {k} >> ~/dispatch/slot{k}.log 2>&1 < /dev/null & sleep 1; echo started")
    code, out, _ = AD.ssh(ip, cmd)
    return code == 0 and "started" in out


class NoHub:
    def __init__(self, *a, **k):
        self.finished = set()

    def refresh(self, names):
        return self.finished


def install():
    AD.WAIT_FOR_DOWN_VM = True  # an evicted run waits for its own VM (its checkpoints): moving restarts it from step 0
    AD.PREFER_MINUTES = 30
    AD.all_jobs = p15_jobs
    AD.done_in_repo = p15_done_any
    AD.fetch_finished = p15_fetch_any
    AD.Hub = NoHub
    AD.SLOT_SH = p15_slot_sh()
    AD.PROBE = p15_probe()
    AD.prepare_worker = p15_prepare_worker
    AD.start = p15_start


def forget_prepared():
    """A restart is how new code reaches the VMs: every worker is prepared again (git checkout of --sha, slot15.sh)
    before its next job starts. Running jobs are untouched (they keep their processes and their slot15.sh inode)."""
    path = AD.DIR / "state.json"
    if path.exists():
        state = json.loads(path.read_text())
        state["prepared"] = []
        path.write_text(json.dumps(state, indent=1))


if __name__ == "__main__":
    install()
    if "--dry_run" not in sys.argv:
        forget_prepared()
    AD.main()
