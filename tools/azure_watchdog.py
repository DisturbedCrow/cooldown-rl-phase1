"""Watch the Azure Spot RL lanes (configs/stage4/azure_lanes.json): restart evicted VMs, stop finished ones.

    python tools/azure_watchdog.py --sha <commit> [--every 600] [--key ~/.ssh/cooldown_probe]

Every round, for each lane VM:
- **evicted** (Spot deallocates it): ``az vm start``, then relaunch ``lane.sh`` and after it ``lane2.sh`` in one shell
  (so they never share the GPU). tools/colab_rl.py skips a run already finished in ~/prerl/rl and rl.grpo resumes an
  unfinished one from its newest checkpoint, so the restarted lane picks up where it was cut. Logs are appended.
- **finished** (no lane process, both job lists ended, every run's segment.json says finished and runs/<name>/ is on
  the Hub): ``az vm deallocate`` - compute billing stops, the disk and its files stay (reversible; nothing deleted).
- **anything else odd** (a lane exited with an unfinished run, ssh fails): reported, never acted on.
VMs this script deallocated are remembered in its state file, so they are not "restarted" as evictions.
"""
import argparse
import json
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / "runs" / "azure_watchdog_state.json"  # runs/ is git-ignored


def az(*args, timeout=600):
    r = subprocess.run(["az", *args, "-o", "json"], capture_output=True, text=True, timeout=timeout)
    if r.returncode:
        raise RuntimeError(f"az {' '.join(args[:3])}: {(r.stderr or r.stdout).strip()[-300:]}")
    return json.loads(r.stdout) if r.stdout.strip() else None


def ssh(ip, key, cmd, timeout=60):
    r = subprocess.run(["ssh", "-n", "-i", key, "-o", "ConnectTimeout=15", "-o", "StrictHostKeyChecking=accept-new",
                        f"crl@{ip}", cmd], capture_output=True, text=True, timeout=timeout)
    return r.returncode, r.stdout


PROBE = r'''python3 - <<'PY'
import json, os, subprocess
from pathlib import Path
ps = subprocess.run(["ps", "-eo", "args"], capture_output=True, text=True).stdout.splitlines()
alive = any(a.startswith(("bash lane.sh", "bash lane2.sh", "bash resume.sh", "python -m train.rl_pod")) for a in ps)
names = [j["name"] for f in ("jobs.json", "jobs2.json") if Path(f).exists() for j in json.load(open(f))]
seg = {}
for n in names:
    p = Path("prerl/rl") / n / "segment.json"
    seg[n] = json.loads(p.read_text()).get("finished", False) if p.exists() else None
logs = {f: ("EXIT " in Path(f).read_text()[-400:]) if Path(f).exists() else False for f in ("lane.log", "lane2.log")}
print(json.dumps({"alive": alive, "finished": seg, "lane_exits": logs}))
PY'''


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--sha", required=True, help="commit a relaunched lane checks out")
    p.add_argument("--every", type=float, default=600)
    p.add_argument("--key", default=str(Path.home() / ".ssh/cooldown_probe"))
    p.add_argument("--hub_repo", default="vivek008g/cooldown-rl-phase1-ckpts")
    args = p.parse_args(argv)
    state = json.loads(STATE.read_text()) if STATE.exists() else {"deallocated_done": []}
    while True:
        lanes = json.loads((ROOT / "configs/stage4/azure_lanes.json").read_text())["lanes"]
        report = {"time": time.strftime("%H:%M"), "vms": {}}
        try:
            vms = {v["name"]: v for v in az("vm", "list", "-d", "--query",
                                            "[?starts_with(name,'crl-t4-')].{name:name,rg:resourceGroup,power:powerState}")}
        except Exception as exc:
            vms = {}
            report["error"] = str(exc)[:300]
        try:
            from huggingface_hub import HfApi
            hub = {f.split("/")[1] for f in HfApi().list_repo_files(args.hub_repo) if f.startswith("runs/rl-") and f.endswith("/segment.json")}
        except Exception as exc:
            hub = None
            report["hub_error"] = str(exc)[:200]
        for lane in lanes:
            name, ip = lane["vm"], lane["ip"]
            vm = vms.get(name)
            if vm is None:
                report["vms"][name] = "not listed"
                continue
            if name in state["deallocated_done"]:
                report["vms"][name] = "done (deallocated)"
                continue
            if vm["power"] != "VM running":
                try:
                    az("vm", "start", "-g", vm["rg"], "-n", name, timeout=900)
                    time.sleep(60)
                    tc = lane.get("task_config", "configs/stage4/task_config_track_n.json")
                    cmd = (f"printf '%s\\n' 'bash lane.sh {args.sha} azure-{name} {tc} >> lane.log 2>&1' "
                           f"'bash lane2.sh {args.sha} azure-{name}-b2 >> lane2.log 2>&1' > resume.sh; "
                           f"echo \"RESUMED_AFTER_EVICTION $(date -u +%FT%TZ)\" >> lane.log; "
                           f"setsid nohup bash resume.sh > /dev/null 2>&1 < /dev/null & sleep 1; echo relaunched")
                    for _ in range(10):
                        code, out = ssh(ip, args.key, cmd)
                        if code == 0:
                            break
                        time.sleep(30)
                    report["vms"][name] = f"was {vm['power']}: started, {out.strip() or 'ssh failed'}"
                except Exception as exc:
                    report["vms"][name] = f"was {vm['power']}: start failed ({str(exc)[:160]}); retry next round"
                continue
            try:
                code, out = ssh(ip, args.key, PROBE)
                info = json.loads(out.strip().splitlines()[-1])
            except Exception as exc:
                report["vms"][name] = f"probe failed: {str(exc)[:120]}"
                continue
            fin = info["finished"]
            done = sum(1 for v in fin.values() if v)
            if info["alive"]:
                report["vms"][name] = f"running, {done}/{len(fin)} finished"
                continue
            all_done = fin and all(fin.values()) and all(info["lane_exits"].values())
            on_hub = hub is not None and all(n in hub for n in fin)
            if all_done and on_hub:
                try:
                    az("vm", "deallocate", "-g", vm["rg"], "-n", name, timeout=900)
                    state["deallocated_done"].append(name)
                    STATE.parent.mkdir(parents=True, exist_ok=True)
                    STATE.write_text(json.dumps(state, indent=1))
                    report["vms"][name] = f"all {len(fin)} runs finished and on the Hub: deallocated"
                except Exception as exc:
                    report["vms"][name] = f"finished, deallocate failed: {str(exc)[:120]}"
            else:
                missing = [n for n, v in fin.items() if not v]
                report["vms"][name] = f"NEEDS A LOOK: no lane process; unfinished {missing}; on hub {on_hub}"
        print(json.dumps(report), flush=True)
        if not args.every:
            return
        time.sleep(args.every)


if __name__ == "__main__":
    main()
