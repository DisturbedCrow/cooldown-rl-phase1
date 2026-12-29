"""One queue for every RL run still to do, handed to whichever Azure GPU slot frees first; failures re-run.

    python tools/azure_dispatch.py --sha <commit> [--every 60]

Workers come from runs/dispatch/workers.json (re-read every round; git-ignored), e.g.
    {"crl-t4-01": {"ip": "...", "rg": "rg-cooldown-rl-scus", "gpu": "T4", "slots": 1},
     "crl-a100-01": {"ip": "...", "rg": "rg-cooldown-rl-sea", "gpu": "A100", "slots": 2}}
Jobs: the 63 Stage 4 jobs (configs/stage4/lanes.json; dicts from tools/push_wave2.py, x1_plan.json, kl_plan.json)
plus runs/dispatch/extra_jobs.json (Track S RL; "gpu": "A100" pins a job to the A100). Order: X1 first (the longest
runs), then wave 2, then KL; an A100 slot takes an A100-only job first when one is ready.

A job is done when runs/<name>/segment.json in the checkpoint repo says finished, or results/stage4/*/<name>/ has
one. A VM whose fixed lane (lane.sh / lane2.sh / resume.sh) still runs keeps its lists' jobs: they are not dispatched.
Each started job runs ``train.rl_pod`` for that one job in its slot (~/dispatch/slot<k>.*). A job that ends without
a finished segment is queued again (at most 3 attempts) and the failure (log tail) is written to the dispatch log.
An evicted (deallocated) worker is started again and its jobs go back to the front of the queue. A worker with
nothing left to do is deallocated (never deleted). State: runs/dispatch/state.json; log: runs/dispatch/dispatch.log.
"""
import argparse
import base64
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
DIR = ROOT / "runs" / "dispatch"
HUB = "vivek008g/cooldown-rl-phase1-ckpts"
KEY = str(Path.home() / ".ssh/cooldown_probe")
TRACK_N = "configs/stage4/task_config_track_n.json"
X1 = "configs/stage4/task_config_x1.json"
RESULT_DIRS = ("sweep", "wave2", "colab", "x1", "kl", "azure")
A100_VLLM_MEM = 0.06  # x 80 GB = the 4.6 GB a T4 lane's vLLM gets (0.30 x 15 GB); a non-identity key in rl/grpo.py
MAX_ATTEMPTS = 3
PREFER_MINUTES = 20  # a job that failed or was evicted waits this long for its own VM (its checkpoints are there)
WAIT_FOR_DOWN_VM = False  # Phase 1.5 sets True: within PREFER_MINUTES the job waits even while its VM is restarting


def log(msg, **f):
    line = json.dumps({"t": time.strftime("%H:%M:%S"), "msg": msg, **f})
    print(line, flush=True)
    DIR.mkdir(parents=True, exist_ok=True)
    with (DIR / "dispatch.log").open("a") as fh:
        fh.write(line + "\n")


def stage4_jobs():
    """name -> job dict (with task_config) for the 63 Stage 4 jobs, in dispatch priority order."""
    from push_wave2 import jobs as wave2_jobs
    x1 = [{**j, "task_config": X1} for j in json.loads((ROOT / "configs/stage4/x1_plan.json").read_text())["jobs"]]
    w2 = [{**j, "task_config": TRACK_N} for j in wave2_jobs(3e-5, 1e-5)]
    kl = [{**j, "task_config": TRACK_N} for j in json.loads((ROOT / "configs/stage4/kl_plan.json").read_text())["jobs"]]
    out = {}
    for j in x1 + w2 + kl:
        out.setdefault(j["name"], j)
    lanes = json.loads((ROOT / "configs/stage4/lanes.json").read_text())["lanes"]
    wanted = {n for lane in lanes for n in lane["jobs"]}
    missing = wanted - set(out)
    if missing:
        raise SystemExit(f"jobs in lanes.json without a definition: {sorted(missing)}")
    return {n: j for n, j in out.items() if n in wanted}


def all_jobs():
    jobs = stage4_jobs()
    extra = DIR / "extra_jobs.json"
    if extra.exists():
        for j in json.loads(extra.read_text()):
            jobs.setdefault(j["name"], j)
    return jobs


def for_gpu(job, gpu):
    """The job dict a slot of this GPU runs (A100: the vLLM memory share merged into the job's own --set)."""
    job = json.loads(json.dumps(job))
    job.pop("gpu", None)
    if gpu == "A100":
        args = list(job.get("args", []))
        if "--set" in args:
            args.insert(args.index("--set") + 1, f"vllm_gpu_memory_utilization={A100_VLLM_MEM}")
        else:
            args += ["--set", f"vllm_gpu_memory_utilization={A100_VLLM_MEM}"]
        job["args"] = args
    return job


def done_in_repo(name):
    return any((ROOT / "results/stage4" / d / name / "segment.json").exists() for d in RESULT_DIRS)


class Hub:
    def __init__(self, repo=HUB):
        self.repo, self.finished = repo, set()

    def refresh(self, names):
        from huggingface_hub import HfApi, hf_hub_download
        files = set(HfApi().list_repo_files(self.repo))
        for n in names:
            if n in self.finished or f"runs/{n}/segment.json" not in files:
                continue
            try:
                seg = json.loads(Path(hf_hub_download(self.repo, f"runs/{n}/segment.json")).read_text())
                if seg.get("finished"):
                    self.finished.add(n)
            except Exception:
                pass
        return self.finished


def ssh(ip, cmd, timeout=60, stdin=None):
    r = subprocess.run(["ssh", "-i", KEY, "-o", "ConnectTimeout=15", "-o", "StrictHostKeyChecking=accept-new",
                        f"crl@{ip}", cmd], capture_output=True, text=True, timeout=timeout, input=stdin,
                       stdin=None if stdin is not None else subprocess.DEVNULL)
    return r.returncode, r.stdout, r.stderr


PROBE = r'''python3 - <<'PY'
import json, os, re, subprocess
from pathlib import Path
ps = subprocess.run(["ps", "-eo", "pid,args"], capture_output=True, text=True).stdout.splitlines()
args = [l.strip().split(None, 1)[1] if len(l.strip().split(None, 1)) > 1 else "" for l in ps[1:]]
first = any(a.startswith(("bash lane.sh", "bash resume.sh")) for a in args)
second = any(a.startswith("bash lane2.sh") for a in args)
fixed = first or second or any(a.startswith("bash drain.sh") for a in args)
reserved = []  # only the list a live fixed lane can still reach: lane.sh/resume.sh -> both lists, lane2.sh -> its own
for f in (("jobs.json", "jobs2.json") if first or not second else ("jobs2.json",)):
    if Path(f).exists():
        reserved += [j["name"] for j in json.load(open(f))]
newest = sorted(Path("prerl/rl").glob("rl-*/"), key=lambda q: q.stat().st_mtime)[-1:] if Path("prerl/rl").exists() else []
reserved += [q.name for q in newest] if fixed else []
d = Path("dispatch"); slots = {}
for jf in sorted(d.glob("slot*.job")) if d.exists() else []:
    k = jf.stem[4:]
    rc = d / f"slot{k}.rc"
    alive = any(re.match(rf"bash (\S*/)?slot(15)?\.sh {k}(\s|$)", a) for a in args)  # Phase 1.5: ~/slot15.sh k
    slots[k] = {"job": json.load(open(jf))["name"], "alive": alive, "rc": rc.read_text().split() if rc.exists() else None}
chain = any("train.runpod_chain" in a for a in args)
finished = {}
for seg in list(Path("prerl").glob("rl/rl-*/segment.json")) + list(Path(".").glob("prerl-d*/rl/rl-*/segment.json")):
    try:
        if json.loads(seg.read_text()).get("finished"):
            finished[seg.parent.name] = str(seg.parent.resolve())
    except Exception:
        pass
print(json.dumps({"fixed": fixed, "reserved": reserved, "slots": slots, "chain": chain, "finished": finished}))
PY'''

SLOT_SH = r'''#!/usr/bin/env bash
# One dispatched RL job in slot $1 (tools/azure_dispatch.py): train.rl_pod for that job alone, then ~/dispatch/slot$1.rc.
K="$1"; D=~/dispatch; J=$D/slot$K.job
name=$(python3 -c "import json;print(json.load(open('$J'))['name'])")
tc=$(python3 -c "import json;print(json.load(open('$J')).get('task_config','configs/stage4/task_config_track_n.json'))")
work=$(python3 -c "import json;print(json.load(open('$J')).get('work','$HOME/prerl'))")
jobs=$(python3 -c "import json;j=json.load(open('$J'));[j.pop(k,None) for k in ('task_config','work')];print(json.dumps([j]))")
cd ~/code-rl && . ~/venv/bin/activate
export PYTHONPATH=~/code-rl HF_HUB_DISABLE_PROGRESS_BARS=1
echo "SLOT_START $K $name $(date -u +%FT%TZ)"
python -m train.rl_pod --jobs "$jobs" --hub_repo vivek008g/cooldown-rl-phase1-ckpts --pod_tag "azure-$(hostname)-d$K" \
  --work "$work" --task_config "$tc"
rc=$?
echo "$name $rc $(date -u +%FT%TZ)" > $D/slot$K.rc
echo "SLOT_END $K $name rc=$rc $(date -u +%FT%TZ)"
'''


def prepare_worker(ip, sha):
    """~/code-rl at the dispatch commit (separate from ~/code, which a fixed lane or the Track S chain may use)."""
    cmd = (f"mkdir -p ~/dispatch; [ -d ~/code-rl ] || git clone -q https://github.com/DisturbedCrow/cooldown-rl-phase1 "
           f"~/code-rl; cd ~/code-rl && git fetch -q && git checkout -q {sha} && cat > ~/slot.sh && echo ready")
    code, out, err = ssh(ip, cmd, timeout=180, stdin=SLOT_SH)
    return code == 0 and "ready" in out


def start(ip, k, job, gpu):
    job = for_gpu(job, gpu)
    job.setdefault("work", f"/home/crl/prerl-d{k}" if gpu == "A100" else "/home/crl/prerl")
    b64 = base64.b64encode(json.dumps(job).encode()).decode()
    cmd = (f"mkdir -p ~/dispatch; rm -f ~/dispatch/slot{k}.rc; echo {b64} | base64 -d > ~/dispatch/slot{k}.job; "
           f"setsid nohup bash ~/slot.sh {k} >> ~/dispatch/slot{k}.log 2>&1 < /dev/null & sleep 1; echo started")
    code, out, _ = ssh(ip, cmd)
    return code == 0 and "started" in out


SMALL = ("config.json", "segment.json", "eval.jsonl", "steps.jsonl", "rollouts.jsonl")


def fetch_finished(ip, name, remote_dir):
    """Copy a finished run's small files from the VM into results/stage4/azure/<name>/ (the Hub refused uploads:
    private storage limit, 2026-12-28 04:38). Never overwrites a copy already there."""
    dest = ROOT / "results/stage4/azure" / name
    if (dest / "segment.json").exists():
        return True
    tmp = DIR / "fetch" / name
    tmp.mkdir(parents=True, exist_ok=True)
    srcs = [f"crl@{ip}:{remote_dir}/{f}" for f in SMALL]
    r = subprocess.run(["scp", "-q", "-i", KEY, "-o", "ConnectTimeout=15", *srcs, str(tmp)], capture_output=True, text=True,
                       timeout=180)
    if not (tmp / "segment.json").exists() or not json.loads((tmp / "segment.json").read_text()).get("finished"):
        return False
    dest.mkdir(parents=True, exist_ok=True)
    for f in SMALL:
        if (tmp / f).exists():
            (dest / f).write_bytes((tmp / f).read_bytes())
    return True


def failure_tail(ip, k, name):
    _, out, _ = ssh(ip, f"tail -c 1500 ~/prerl*/rl/{name}.log 2>/dev/null | tail -12; tail -3 ~/dispatch/slot{k}.log")
    return out[-1500:]


def az(*args, timeout=600):
    r = subprocess.run(["az", *args, "-o", "json"], capture_output=True, text=True, timeout=timeout)
    if r.returncode:
        raise RuntimeError((r.stderr or r.stdout).strip()[-300:])
    return json.loads(r.stdout) if r.stdout.strip() else None


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--sha", required=True)
    p.add_argument("--every", type=float, default=60)
    p.add_argument("--dry_run", action="store_true", help="one round, print the plan, start nothing")
    args = p.parse_args(argv)
    DIR.mkdir(parents=True, exist_ok=True)
    state_path = DIR / "state.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else {}
    state.setdefault("attempts", {})
    state.setdefault("running", {})  # name -> [vm, slot]
    state.setdefault("prepared", [])
    state.setdefault("deallocated", [])
    state.setdefault("failed_for_good", [])
    state.setdefault("prefer", {})  # name -> [vm, unix time]; runs/dispatch/prefer.json adds hand-set ones
    hub = Hub()
    rounds = 0
    while True:
        rounds += 1
        workers = json.loads((DIR / "workers.json").read_text())
        jobs = all_jobs()
        try:
            finished = hub.refresh(list(jobs))
        except Exception as exc:
            log("hub refresh failed", error=str(exc)[:200])
            finished = hub.finished
        done = {n for n in jobs if n in finished or done_in_repo(n)}
        power = {}
        if rounds % 5 == 1:
            try:
                power = {v["name"]: v["power"] for v in az("vm", "list", "-d", "--query",
                                                           "[].{name:name,power:powerState}")}
            except Exception as exc:
                log("az vm list failed", error=str(exc)[:200])
        reserved, probes = set(), {}
        for vm, w in workers.items():
            if vm in state["deallocated"]:
                continue
            if power and power.get(vm) not in (None, "VM running") and w.get("slots", 0) > 0:
                lost = [n for n, (v, _) in state["running"].items() if v == vm]
                for n in lost:
                    state["running"].pop(n)
                    state["prefer"][n] = [vm, time.time()]
                    state["attempts"][n] = max(0, state["attempts"].get(n, 1) - 1)  # an eviction is not a failed attempt
                log("worker not running: starting it again; its jobs go back to the queue", vm=vm,
                    power=power.get(vm), requeued=lost)
                try:
                    az("vm", "start", "-g", w["rg"], "-n", vm, "--no-wait", timeout=300)
                except Exception as exc:
                    log("start failed", vm=vm, error=str(exc)[:200])
                if vm in state["prepared"]:
                    state["prepared"].remove(vm)
                continue
            try:
                code, out, _ = ssh(w["ip"], PROBE)
                probes[vm] = json.loads(out.strip().splitlines()[-1])
            except Exception as exc:
                log("probe failed", vm=vm, error=str(exc)[:160])
                continue
            if probes[vm]["fixed"]:
                reserved |= set(probes[vm]["reserved"])
        held_file = DIR / "held_jobs.json"  # jobs given to a Kaggle/Colab lane: dispatched only when a slot has nothing else
        held = set(json.loads(held_file.read_text())) if held_file.exists() else set()
        stolen_file = DIR / "stolen.json"  # held jobs taken by an idle Azure slot; tools/kaggle_q.py deletes their kernel
        stolen = set(json.loads(stolen_file.read_text())) if stolen_file.exists() else set()
        held -= stolen
        kr = DIR / "kaggle_running.json"  # jobs inside a RUNNING Kaggle kernel: never taken back
        kaggle_running = set(json.loads(kr.read_text())) if kr.exists() else set()
        for vm, pr in probes.items():  # finished runs on the VMs themselves (independent of the Hub)
            for name, rdir in pr.get("finished", {}).items():
                if name in jobs and name not in done:
                    try:
                        if fetch_finished(workers[vm]["ip"], name, rdir):
                            done.add(name)
                            log("finished run copied from the VM", job=name, vm=vm)
                    except Exception as exc:
                        log("fetch failed", job=name, vm=vm, error=str(exc)[:160])
        # slot results
        for vm, pr in probes.items():
            for k, s in pr["slots"].items():
                name = s["job"]
                if not s["alive"] and s["rc"] is None and state["running"].get(name) == [vm, k] \
                        and time.time() - state.get("started_at", {}).get(name, 0) > 600:
                    # the slot's process is gone with no result: the VM restarted under it (an eviction seen by an
                    # earlier dispatcher, or a reboot). As for a deallocated worker: back to the queue, same VM.
                    state["running"].pop(name)
                    state["prefer"][name] = [vm, time.time()]
                    state["attempts"][name] = max(0, state["attempts"].get(name, 1) - 1)
                    log("slot died without a result (VM restarted): queued again", job=name, vm=vm, slot=k)
                    continue
                if s["alive"] or s["rc"] is None or state["running"].get(name) != [vm, k]:
                    continue
                state["running"].pop(name)
                if name not in done:  # rl_pod pushes the run just before the slot writes its rc: look again now
                    try:
                        done |= {name} & hub.refresh([name])
                    except Exception:
                        pass
                if name in done:
                    log("job finished", job=name, vm=vm, slot=k)
                else:
                    a = state["attempts"].get(name, 0)
                    tail = failure_tail(workers[vm]["ip"], k, name)
                    if a >= MAX_ATTEMPTS:
                        state["failed_for_good"].append(name)
                        log("JOB FAILED FOR GOOD", job=name, vm=vm, attempts=a, tail=tail)
                    else:
                        state["prefer"][name] = [vm, time.time()]
                        log("JOB FAILED: queued again", job=name, vm=vm, attempt=a, rc=s["rc"], tail=tail)
        busy = {(v, k) for n, (v, k) in state["running"].items()}
        todo = [n for n in jobs if n not in done and n not in reserved and n not in state["running"]
                and n not in state["failed_for_good"] and n not in held]
        spare = [n for n in jobs if n in held and n not in done and n not in state["running"] and n not in kaggle_running]
        hand = json.loads((DIR / "prefer.json").read_text()) if (DIR / "prefer.json").exists() else {}
        prefer = {n: v for n, (v, t0) in state["prefer"].items() if time.time() - t0 < PREFER_MINUTES * 60}
        prefer.update(hand)
        up = {v for v in workers if v not in state["deallocated"] and v in probes}
        started = []
        for vm, w in workers.items():
            pr = probes.get(vm)
            if pr is None or pr["fixed"] or vm in state["deallocated"] or w.get("slots", 0) <= 0:
                continue
            free = [str(k) for k in range(w["slots"]) if (vm, str(k)) not in busy
                    and not (pr["slots"].get(str(k)) or {}).get("alive")]
            for k in free:
                ok = [n for n in todo if jobs[n].get("gpu") in (None, w["gpu"])
                      and (prefer.get(n) in (None, vm) or (not WAIT_FOR_DOWN_VM and prefer.get(n) not in up))]
                pick = next((n for n in ok if prefer.get(n) == vm), None)
                if pick is None and w["gpu"] == "A100":
                    pick = next((n for n in ok if jobs[n].get("gpu") == "A100"), None)
                pick = pick or (ok[0] if ok else None)
                if pick is None:  # nothing else: take a job a Kaggle/Colab lane still holds (any GPU, amendment 01:52)
                    pick = next((n for n in reversed(spare) if n not in state["running"]), None)
                    if pick is not None:
                        stolen.add(pick)
                        stolen_file.write_text(json.dumps(sorted(stolen)))
                        spare.remove(pick)
                        log("took a held job (its Kaggle kernel is deleted if still queued)", job=pick, vm=vm)
                if pick is None:
                    break
                if args.dry_run:
                    started.append([pick, vm, k])
                    todo.remove(pick)
                    continue
                if vm not in state["prepared"]:
                    if not prepare_worker(w["ip"], args.sha):
                        log("prepare failed", vm=vm)
                        break
                    state["prepared"].append(vm)
                job_def = dict(jobs[pick])
                sticky = state.setdefault("work", {}).get(pick)
                if sticky and sticky[0] == vm:  # resume in the folder that holds its checkpoints (evictions reshuffle slots)
                    job_def["work"] = sticky[1]
                if w["gpu"] == "A100":
                    job_def.setdefault("work", f"/home/crl/prerl-d{k}")
                state["work"][pick] = [vm, job_def.get("work", "/home/crl/prerl")]
                if start(w["ip"], k, job_def, w["gpu"]):
                    state["attempts"][pick] = state["attempts"].get(pick, 0) + 1
                    state["running"][pick] = [vm, k]
                    state.setdefault("started_at", {})[pick] = time.time()
                    if pick in todo:
                        todo.remove(pick)
                    started.append([pick, vm, k])
                    log("job started", job=pick, vm=vm, slot=k, gpu=w["gpu"], attempt=state["attempts"][pick])
        # idle workers with nothing left for them: deallocate (never delete)
        for vm, w in workers.items():
            pr = probes.get(vm)
            if args.dry_run or pr is None or pr["fixed"] or pr["chain"] or vm in state["deallocated"] \
                    or w.get("slots", 0) <= 0:
                continue
            mine = [n for n in todo + spare if jobs[n].get("gpu") in (None, w["gpu"])]
            running_here = [n for n, (v, _) in state["running"].items() if v == vm]
            pending_extra = (DIR / f"hold_{vm}").exists()  # a hold file keeps a worker up for jobs not queued yet
            if not mine and not running_here and not pending_extra and not reserved:
                try:
                    az("vm", "deallocate", "-g", w["rg"], "-n", vm, "--no-wait", timeout=300)
                    state["deallocated"].append(vm)
                    log("worker idle with nothing left: deallocated (not deleted)", vm=vm)
                except Exception as exc:
                    log("deallocate failed", vm=vm, error=str(exc)[:200])
        state_path.write_text(json.dumps(state, indent=1))
        summary = {"done": len(done), "of": len(jobs), "running": len(state["running"]), "queued": len(todo),
                   "reserved_by_fixed_lanes": len(reserved - done), "held_for_kaggle": len(spare),
                   "failed_for_good": state["failed_for_good"]}
        if args.dry_run:
            print(json.dumps({**summary, "would_start": started, "todo_head": todo[:8]}, indent=1))
            return summary
        if rounds % 5 == 1 or started:
            log("round", **summary)
        if not todo and not spare and not state["running"] and not reserved and not (kaggle_running - done):
            log("ALL JOBS DONE", **summary)
            return summary
        time.sleep(args.every)


if __name__ == "__main__":
    main()
