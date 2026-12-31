"""Phase 1.6 queue (PREREG lane rule + R14): Phase 1.5's slot machinery on Phase 1.6 jobs, with priorities.

    python tools/p16_dispatch.py --sha <commit> [--every 60] [--dry_run]

Jobs: every ``configs/phase16/jobs/*.json`` (a list of job dicts; Phase 1.5's two kinds: ``rl`` = train.rl_pod
for one run, ``cmd`` = ``python <script> <args> --out ~/p15/<name>``), each with
  name   ``rl-p16-<item>-...`` or ``p16-<item>-...`` (results in ``results/phase16/<wave>/<name>/``),
  wave   the results subfolder, part 1 | 2 | 3 (R14), gpu "T4" | "A100" | null (either),
  after  optional list of job names that must be done first (e.g. a final's measurement after its run).
Order (R14): part, then file name, then list order. **Lane rule:** a part-3 job never starts on the A100 while any
part-1/2 job is not done; a T4 slot takes a part-3 job only when no part-1/2 job it could run is eligible; every
slot given to a part-1/2 job while a part-3 job was eligible for it is logged once per (part-3 job, slot kind) to
``results/phase16/decisions.jsonl`` (rule R14). Workers: ``runs/dispatch16/workers.json`` (Phase 1.5's format).

Engineering (as Phase 1.5): finished runs are copied from the VM (small files; RL runs push their checkpoints to the
Hub from the VM); a failed job is re-queued (≤ 3 attempts; an eviction is not an attempt) and prefers its own VM for
30 min (its checkpoints are there); an evicted (deallocated by Azure) VM that has work is started again; a VM idle
for 15 min with nothing eligible for it is deallocated (never deleted); a deallocated VM is started again when a job
becomes eligible for its GPU type. State and log in ``runs/dispatch16/``.
"""
import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import azure_dispatch as AD  # noqa: E402
import p15_dispatch as P15  # noqa: E402

JOBS_DIR = ROOT / "configs/phase16/jobs"
RESULTS = ROOT / "results/phase16"
DIR = ROOT / "runs" / "dispatch16"
DECISIONS = RESULTS / "decisions.jsonl"
MAX_ATTEMPTS = 5  # vLLM start-up memory races on the shared A100 fail a job before any step; they are retried
STARTS_PER_ROUND = 2  # per VM: staggered starts, so vLLM memory profiling of new jobs does not overlap
PREFER_MINUTES = 30
IDLE_MINUTES = 15
A100_RL_MAX = 5  # A41 (the human: "use all gpus"): five RL runs fit (0.06 x 80 GB vLLM + ~5 GB each); RL runs sharing the A100 with Part 1's measurement jobs (PREREG hardware rule), at most this many


def p16_jobs():
    """name -> job, in R14 order (part, file name, list order)."""
    rows = []
    for fi, f in enumerate(sorted(JOBS_DIR.glob("*.json"))):
        for li, j in enumerate(json.loads(f.read_text())):
            if not j["name"].startswith(("rl-p16-", "p16-")) or "wave" not in j or j.get("part") not in (1, 2, 3):
                raise SystemExit(f"{f}: job {j.get('name')} needs an rl-p16-/p16- name, a wave and a part 1-3")
            rows.append(((j["part"], fi, li), j))
    out = {}
    for _, j in sorted(rows, key=lambda x: x[0]):
        if j["name"] in out:
            raise SystemExit(f"duplicate job {j['name']}")
        out[j["name"]] = j
    for j in out.values():
        for dep in j.get("after", []):
            if dep not in out:
                raise SystemExit(f"job {j['name']}: unknown dependency {dep}")
    return out


def measured(path):
    try:
        return json.loads(Path(path).read_text())["meta"]["finished"]
    except Exception:
        return False


def p16_fetch(ip, name, remote_dir):
    """Phase 1.5's copy of a finished run, but a run with post_measure counts only once its loss.json is finished (the
    VM writes segment.json, then measures; a copy in between had an empty loss.json, 06:37 on 2026-12-31)."""
    jobs = p16_jobs()
    if jobs.get(name, {}).get("post_measure"):
        dest = P15.result_dir(name, jobs)
        if (dest / "segment.json").exists() and not measured(dest / "loss.json"):
            import subprocess
            tmp = DIR / "fetch" / name
            tmp.mkdir(parents=True, exist_ok=True)
            subprocess.run(["scp", "-q", "-i", AD.KEY, "-o", "ConnectTimeout=15", f"crl@{ip}:{remote_dir}/loss.json",
                            str(tmp / "loss.json")], capture_output=True, timeout=180)
            if measured(tmp / "loss.json"):
                (dest / "loss.json").write_bytes((tmp / "loss.json").read_bytes())
            return measured(dest / "loss.json")
        ok = _p15_fetch(ip, name, remote_dir)
        return ok and measured(P15.result_dir(name, jobs) / "loss.json")
    return _p15_fetch(ip, name, remote_dir)


def p16_done(name):
    jobs = p16_jobs()
    if jobs.get(name, {}).get("post_measure") and jobs[name].get("kind", "rl") == "rl":
        return P15.p15_done(name) and measured(P15.result_dir(name, jobs) / "loss.json")
    return _p15_done_any(name)


_p15_fetch, _p15_done_any = P15.p15_fetch, P15.p15_done_any


def prepare_with_gpu_check(ip, sha, vm=None, rg=None):
    """Phase 1.5's prepare, after checking the GPU: a VM restarted onto a bad host had no CUDA device
    (RmInitAdapter failed, 12:10 on 2026-12-31) and failed every job; `az vm redeploy` fixed it. Such a VM is
    redeployed (moved to another host, never deleted) and gets no job until it shows a GPU."""
    code, out, _ = AD.ssh(ip, "nvidia-smi --query-gpu=name --format=csv,noheader 2>&1 | head -1")
    if code != 0 or "No devices" in out or not out.strip():
        AD.log("no GPU on the VM: redeploying it (not deleted)", vm=vm, out=out.strip()[:120])
        if vm and rg:
            try:
                AD.az("vm", "redeploy", "-g", rg, "-n", vm, "--no-wait", timeout=300)
            except Exception as exc:
                AD.log("redeploy failed", vm=vm, error=str(exc)[:200])
        return False
    return P15.p15_prepare_worker(ip, sha)


def install():
    """Point Phase 1.5's helpers at Phase 1.6's folders and jobs (they read these module globals at call time)."""
    P15.JOBS_DIR, P15.RESULTS = JOBS_DIR, RESULTS
    P15.p15_jobs = p16_jobs
    P15.p15_fetch = p16_fetch
    AD.DIR = DIR
    AD.SLOT_SH = P15.p15_slot_sh()
    AD.PROBE = P15.p15_probe()


def decide_log(rule, inputs, outcome, runs):
    DECISIONS.parent.mkdir(parents=True, exist_ok=True)
    with DECISIONS.open("a") as f:
        f.write(json.dumps({"time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "rule": rule, "inputs": inputs,
                            "outcome": outcome, "runs_affected": runs}) + "\n")


def gpu_ok(job, gpu):
    return job.get("gpu") in (None, gpu)


def pick_for_slot(eligible, jobs, gpu, vm, prefer, open_parts, rl_running_here=0, group_running=None):
    """The job a free slot of ``vm`` (``gpu``) takes, or None. ``open_parts``: parts with a job not done.
    A job with ``group`` and ``group_max`` waits while ``group_max`` jobs of its group run (anywhere)."""
    group_running = group_running or {}
    cands = [n for n in eligible if gpu_ok(jobs[n], gpu) and prefer.get(n) in (None, vm)
             and not (jobs[n].get("group") and group_running.get(jobs[n]["group"], 0) >= jobs[n].get("group_max", 99))]
    if gpu == "A100" and (1 in open_parts or 2 in open_parts):
        cands = [n for n in cands if jobs[n]["part"] != 3 or jobs[n].get("a100_ok")]  # A41: marked X1 runs may
        if rl_running_here >= A100_RL_MAX:
            cands = [n for n in cands if jobs[n].get("kind", "rl") != "rl" or jobs[n].get("gpu") == "A100"]
    own = [n for n in cands if prefer.get(n) == vm]
    pool = own or cands
    return min(pool, key=lambda n: list(jobs).index(n)) if pool else None


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--sha", required=True)
    p.add_argument("--every", type=float, default=60)
    p.add_argument("--dry_run", action="store_true")
    args = p.parse_args(argv)
    install()
    DIR.mkdir(parents=True, exist_ok=True)
    state_path = DIR / "state.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else {}
    for k, v in (("attempts", {}), ("running", {}), ("prepared", []), ("deallocated", []), ("failed_for_good", []),
                 ("prefer", {}), ("work", {}), ("started_at", {}), ("idle_since", {}), ("r14_logged", [])):
        state.setdefault(k, v)
    if not args.dry_run:
        state["prepared"] = []  # a restart is how new code reaches the VMs
    rounds = 0
    while True:
        rounds += 1
        workers = json.loads((DIR / "workers.json").read_text())
        jobs = p16_jobs()
        done = {n for n in jobs if p16_done(n)}
        power = {}
        if rounds % 5 == 1:
            try:
                power = {v["name"]: v["power"] for v in AD.az("vm", "list", "-d", "--query",
                                                              "[].{name:name,power:powerState}")}
            except Exception as exc:
                AD.log("az vm list failed", error=str(exc)[:200])
        probes = {}
        for vm, w in workers.items():
            if vm in state["deallocated"]:
                continue
            if power and power.get(vm) not in (None, "VM running"):
                lost = [n for n, (v, _) in state["running"].items() if v == vm]
                for n in lost:
                    state["running"].pop(n)
                    state["prefer"][n] = [vm, time.time()]
                    state["attempts"][n] = max(0, state["attempts"].get(n, 1) - 1)
                AD.log("worker not running: starting it again; its jobs go back to the queue", vm=vm,
                       power=power.get(vm), requeued=lost)
                if not args.dry_run:
                    try:
                        AD.az("vm", "start", "-g", w["rg"], "-n", vm, "--no-wait", timeout=300)
                    except Exception as exc:
                        AD.log("start failed", vm=vm, error=str(exc)[:200])
                if vm in state["prepared"]:
                    state["prepared"].remove(vm)
                continue
            try:
                code, out, _ = AD.ssh(w["ip"], AD.PROBE)
                probes[vm] = json.loads(out.strip().splitlines()[-1])
            except Exception as exc:
                AD.log("probe failed", vm=vm, error=str(exc)[:160])
        for vm, pr in probes.items():  # finished work on the VMs, copied into results/phase16
            for name, rdir in pr.get("finished", {}).items():
                if name in jobs and name not in done:
                    try:
                        if P15.p15_fetch_any(workers[vm]["ip"], name, rdir):
                            done.add(name)
                            AD.log("finished run copied from the VM", job=name, vm=vm)
                    except Exception as exc:
                        AD.log("fetch failed", job=name, vm=vm, error=str(exc)[:160])
        for vm, pr in probes.items():  # slot results
            for k, s in pr["slots"].items():
                name = s["job"]
                if state["running"].get(name) != [vm, k]:
                    continue
                if not s["alive"] and s["rc"] is None and time.time() - state["started_at"].get(name, 0) > 600:
                    state["running"].pop(name)
                    state["prefer"][name] = [vm, time.time()]
                    state["attempts"][name] = max(0, state["attempts"].get(name, 1) - 1)
                    AD.log("slot died without a result (VM restarted): queued again", job=name, vm=vm, slot=k)
                    continue
                if s["alive"] or s["rc"] is None:
                    continue
                state["running"].pop(name)
                if name not in done and P15.p15_fetch_any(workers[vm]["ip"], name,
                                                          pr.get("finished", {}).get(name, f"/home/crl/p15/{name}")):
                    done.add(name)
                if name in done:
                    AD.log("job finished", job=name, vm=vm, slot=k)
                    continue
                a = state["attempts"].get(name, 0)
                tail = AD.failure_tail(workers[vm]["ip"], k, name)
                if jobs[name].get("kind") == "cmd":
                    _, t2, _ = AD.ssh(workers[vm]["ip"], f"tail -c 1500 ~/p15/{name}/job.log")
                    tail = (tail + "\n" + t2)[-2500:]
                if a >= MAX_ATTEMPTS:
                    state["failed_for_good"].append(name)
                    AD.log("JOB FAILED FOR GOOD", job=name, vm=vm, attempts=a, tail=tail)
                else:
                    state["prefer"][name] = [vm, time.time()]
                    AD.log("JOB FAILED: queued again", job=name, vm=vm, attempt=a, rc=s["rc"], tail=tail)
        for n in [n for n in state["running"] if n in done]:  # a finished job's entry (e.g. after a restart) is cleared
            state["running"].pop(n)
        open_parts = {jobs[n]["part"] for n in jobs if n not in done}
        held_file = DIR / "held.json"  # jobs on an Azure ML lane (tools/p16_aml.py): never started here meanwhile
        held = set(json.loads(held_file.read_text())) if held_file.exists() else set()
        colab_file = DIR / "held_colab.json"  # jobs on a Colab lane (tools/p16_make_colab.py)
        held |= set(json.loads(colab_file.read_text())) if colab_file.exists() else set()
        eligible = [n for n in jobs if n not in done and n not in state["running"] and n not in held
                    and n not in state["failed_for_good"] and all(d in done for d in jobs[n].get("after", []))]
        prefer = {n: v for n, (v, t0) in state["prefer"].items() if time.time() - t0 < PREFER_MINUTES * 60}
        busy = {(v, k) for n, (v, k) in state["running"].items()}
        started = []
        for vm, w in workers.items():
            pr = probes.get(vm)
            if pr is None or vm in state["deallocated"] or w.get("slots", 0) <= 0:
                continue
            free = [str(k) for k in range(w["slots"]) if (vm, str(k)) not in busy
                    and not (pr["slots"].get(str(k)) or {}).get("alive")]
            started_here = 0
            here = [n for n, (v, _) in state["running"].items() if v == vm and n in jobs]
            if any(jobs[n].get("wave") == "p2" for n in here):
                continue  # a Part 2 smoke has its GPU to itself (R12 measures its peak memory)
            for k in free:
                if started_here >= STARTS_PER_ROUND:
                    break
                rl_here = sum(1 for n, (v, _) in state["running"].items() if v == vm and n in jobs
                              and jobs[n].get("kind", "rl") == "rl")
                groups = {}
                for n in state["running"]:
                    if n in jobs and jobs[n].get("group"):
                        groups[jobs[n]["group"]] = groups.get(jobs[n]["group"], 0) + 1
                pick = pick_for_slot(eligible, jobs, w["gpu"], vm, prefer, open_parts, rl_here, groups)
                if pick is not None and jobs[pick].get("wave") == "p2" and (
                        [n for n, (v, _) in state["running"].items() if v == vm] or started_here):
                    pick = pick_for_slot([n for n in eligible if jobs[n].get("wave") != "p2"], jobs, w["gpu"], vm,
                                         prefer, open_parts, rl_here, groups)  # it waits for an empty VM
                if pick is None:
                    break
                held3 = [n for n in eligible if jobs[n]["part"] == 3 and gpu_ok(jobs[n], w["gpu"])
                         and prefer.get(n) in (None, vm)]
                if jobs[pick]["part"] != 3 and held3:
                    key = f"{held3[0]}|{w['gpu']}"
                    if key not in state["r14_logged"]:
                        state["r14_logged"].append(key)
                        decide_log("R14", {"slot_gpu": w["gpu"], "vm": vm, "given_to": pick,
                                           "given_part": jobs[pick]["part"], "held": held3[:10]},
                                   "part-3 job held: a part-1/2 job took the lane", held3[:10])
                if args.dry_run:
                    started.append([pick, vm, k])
                    eligible.remove(pick)
                    continue
                if vm not in state["prepared"]:
                    if not prepare_with_gpu_check(w["ip"], args.sha, vm, w["rg"]):
                        AD.log("prepare failed", vm=vm)
                        break
                    state["prepared"].append(vm)
                job_def = dict(jobs[pick])
                for key in ("part", "after", "group", "group_max", "a100_ok"):
                    job_def.pop(key, None)
                sticky = state["work"].get(pick)
                if sticky and sticky[0] == vm:
                    job_def["work"] = sticky[1]
                if w["gpu"] == "A100":
                    job_def.setdefault("work", f"/home/crl/prerl-d{k}")
                state["work"][pick] = [vm, job_def.get("work", "/home/crl/prerl")]
                if P15.p15_start(w["ip"], k, job_def, w["gpu"]):
                    state["attempts"][pick] = state["attempts"].get(pick, 0) + 1
                    state["running"][pick] = [vm, k]
                    state["started_at"][pick] = time.time()
                    eligible.remove(pick)
                    started.append([pick, vm, k])
                    started_here += 1
                    state["idle_since"].pop(vm, None)
                    AD.log("job started", job=pick, vm=vm, slot=k, gpu=w["gpu"], part=jobs[pick]["part"],
                           attempt=state["attempts"][pick])
                    state_path.write_text(json.dumps(state, indent=1))  # a crash later in the round must not forget it
                    if jobs[pick].get("wave") == "p2":
                        break  # nothing starts beside a Part 2 job (21:20 on 2026-12-31 a k = 16 run did, same round)
        # start deallocated VMs when eligible jobs exceed the free slots of the VMs that are up (per GPU type)
        for gpu in sorted({w["gpu"] for w in workers.values()}):
            want = [n for n in eligible if gpu_ok(jobs[n], gpu) and
                    not (gpu == "A100" and jobs[n]["part"] == 3 and (1 in open_parts or 2 in open_parts))]
            up_free = sum(w["slots"] - sum(1 for n, (v, _) in state["running"].items() if v == vm)
                          for vm, w in workers.items() if w["gpu"] == gpu and vm not in state["deallocated"])
            need = len(want) - max(0, up_free)
            for vm, w in workers.items():
                if need <= 0 or args.dry_run:
                    break
                if w["gpu"] != gpu or vm not in state["deallocated"]:
                    continue
                try:
                    AD.az("vm", "start", "-g", w["rg"], "-n", vm, "--no-wait", timeout=300)
                    state["deallocated"].remove(vm)
                    if vm in state["prepared"]:
                        state["prepared"].remove(vm)
                    need -= w["slots"]
                    AD.log("eligible work for a deallocated VM: starting it", vm=vm, first=want[0], waiting=len(want))
                except Exception as exc:
                    AD.log("start failed", vm=vm, error=str(exc)[:200])
        # deallocate a VM idle for IDLE_MINUTES with nothing eligible for it (never delete)
        for vm, w in workers.items():
            pr = probes.get(vm)
            if args.dry_run or pr is None or vm in state["deallocated"] or (DIR / f"hold_{vm}").exists():
                continue
            running_here = [n for n, (v, _) in state["running"].items() if v == vm]
            mine = [n for n in eligible if gpu_ok(jobs[n], w["gpu"])]
            if running_here or mine:
                state["idle_since"].pop(vm, None)
                continue
            t0 = state["idle_since"].setdefault(vm, time.time())
            if time.time() - t0 >= IDLE_MINUTES * 60:
                try:
                    AD.az("vm", "deallocate", "-g", w["rg"], "-n", vm, "--no-wait", timeout=300)
                    state["deallocated"].append(vm)
                    state["idle_since"].pop(vm, None)
                    AD.log("worker idle 15 min with nothing eligible: deallocated (not deleted)", vm=vm)
                except Exception as exc:
                    AD.log("deallocate failed", vm=vm, error=str(exc)[:200])
        state_path.write_text(json.dumps(state, indent=1))
        summary = {"done": len(done), "of": len(jobs), "running": len(state["running"]), "eligible": len(eligible),
                   "failed_for_good": state["failed_for_good"], "open_parts": sorted(open_parts)}
        if args.dry_run:
            print(json.dumps({**summary, "would_start": started, "eligible_head": eligible[:10]}, indent=1))
            return summary
        if rounds % 5 == 1 or started:
            AD.log("round", **summary)
        time.sleep(args.every)


if __name__ == "__main__":
    main()
