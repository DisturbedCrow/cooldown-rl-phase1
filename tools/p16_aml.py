"""Phase 1.6 lanes on the Azure ML low-priority T4 cluster (PREREG A35): Phase 1.6 *cmd* jobs whose outputs are small
files (JSON, logs), never a checkpoint, so nothing has to reach the Hub from the workspace blob store.

    python tools/p16_aml.py submit --lane aml16-1 --sha <commit> --jobs <name> [<name> ...]
    python tools/p16_aml.py collect            # every lane: status; finished jobs' files -> results/phase16/<wave>/<name>/

A lane = one AML job on one node: it runs its cmd jobs one after another exactly as a VM slot does
(``python <script> <args> --out $OUT/<name>``, then ``$OUT/<name>/DONE`` = the return code), with the same software as
every Phase 1.5 lane (vLLM 0.35.0, transformers 5.25.1, the repository at --sha). On a T4 the vLLM share in a job's
args (``vllm_gpu_memory_utilization=0.08`` / ``--vllm_mem 0.08``, an A100 value) is replaced by 0.30, an engineering
value. A preempted lane restarts and skips jobs whose DONE is 0. Jobs given to a lane are held from the VM queue
(runs/dispatch16/held.json) until their result is collected or the lane fails.
"""
import argparse
import base64
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
RG, WS, COMPUTE = "rg-cooldown-rl-scus", "cooldown-p15-ws", "t4-lp"
IMAGE = "docker.io/nvidia/cuda:13.0.0-base-ubuntu24.04"
STATE = ROOT / "runs/aml16/lanes.json"
HELD = ROOT / "runs/dispatch16/held.json"

SCRIPT = r'''set -u
export LD_LIBRARY_PATH=/usr/local/cuda/compat:${LD_LIBRARY_PATH:-}
OUT="$1"; SHA="$2"; JOBS_B64="$3"
apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq python3-venv python3-dev build-essential git > /dev/null
python3 -m venv /tmp/v && . /tmp/v/bin/activate && pip install -q vllm==0.35.0 transformers==5.25.1 2>&1 | tail -1
git clone -q https://github.com/DisturbedCrow/cooldown-rl-phase1 /tmp/code && cd /tmp/code && git checkout -q "$SHA"
nvidia-smi --query-gpu=name,driver_version --format=csv
export PYTHONPATH=/tmp/code HF_HUB_DISABLE_PROGRESS_BARS=1
rc_all=0
while IFS= read -r line; do
  name=$(python3 -c "import json,sys;print(json.loads(sys.argv[1])['name'])" "$line")
  if [ -f "$OUT/$name/DONE" ] && [ "$(cat $OUT/$name/DONE)" = "0" ]; then echo "SKIP $name"; continue; fi
  mkdir -p "$OUT/$name"
  cmd=$(python3 -c "import json,shlex,sys;j=json.loads(sys.argv[1]);print(' '.join(shlex.quote(a) for a in ['python', j['script'], *j['args']]))" "$line")
  echo "START $name $(date -u +%FT%TZ)"
  eval "$cmd --out $OUT/$name" >> "$OUT/$name/job.log" 2>&1
  rc=$?
  echo $rc > "$OUT/$name/DONE"
  echo "END $name rc=$rc $(date -u +%FT%TZ)"
  [ $rc -eq 0 ] || rc_all=$rc
done < <(python3 -c "import json,sys;[print(json.dumps(j)) for j in json.loads(__import__('base64').b64decode(sys.argv[1]))]" "$JOBS_B64")
exit $rc_all
'''


def az(*args, timeout=600):
    r = subprocess.run(["az", *args], capture_output=True, text=True, timeout=timeout)
    return r.returncode, r.stdout, r.stderr


def t4_args(args):
    out = []
    for a in args:
        if a == "vllm_gpu_memory_utilization=0.08":
            a = "vllm_gpu_memory_utilization=0.30"
        out.append(a)
    if "--vllm_mem" in out:
        out[out.index("--vllm_mem") + 1] = "0.30"
    return out


def load_state():
    return json.loads(STATE.read_text()) if STATE.exists() else {}


def save_held(state):
    from p16_dispatch import p16_jobs
    held = sorted({n for lane in state.values() if lane.get("status") not in ("Failed", "Canceled", "collected")
                   for n in lane["jobs"] if n not in lane.get("collected", [])})
    HELD.parent.mkdir(parents=True, exist_ok=True)
    HELD.write_text(json.dumps(held, indent=1))
    return held


def submit(lane, sha, names):
    from p16_dispatch import p16_jobs
    jobs = p16_jobs()
    defs = []
    for n in names:
        j = jobs[n]
        if j.get("kind") != "cmd":
            raise SystemExit(f"{n}: only cmd jobs run on an AML lane")
        args = t4_args(list(j["args"]))
        if j["script"].endswith(("p16_quant.py", "p16_final_measure.py", "p16_prerl_x1.py")) and "--vllm_mem" not in args:
            args += ["--vllm_mem", "0.30"]
        if j["script"].endswith("p16_curv.py") and "--micro" not in args:
            args += ["--micro", "1"]  # 15 GB T4: one 1,024-token row per HVP piece (the HVP sums exactly over pieces)
        defs.append({"name": n, "script": j["script"], "args": args})
    b64 = base64.b64encode(json.dumps(defs).encode()).decode()
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "lane.sh").write_text(SCRIPT)
        yml = f"""$schema: https://azuremlschemas.azureedge.net/latest/commandJob.schema.json
display_name: p16-{lane}
experiment_name: cooldown-p16
code: .
command: bash lane.sh ${{{{outputs.work}}}} {sha} {b64}
outputs:
  work:
    type: uri_folder
    mode: rw_mount
    path: azureml://datastores/workspaceblobstore/paths/p16/{lane}/
environment:
  image: {IMAGE}
compute: azureml:{COMPUTE}
"""
        (Path(tmp) / "job.yml").write_text(yml)
        code, out, err = az("ml", "job", "create", "-f", str(Path(tmp) / "job.yml"), "-g", RG, "-w", WS,
                            "--query", "name", "-o", "tsv")
    if code != 0:
        raise SystemExit(err[-800:])
    name = out.strip().splitlines()[-1]
    state = load_state()
    state[lane] = {"job": name, "sha": sha, "jobs": names, "status": "Submitted", "collected": []}
    STATE.parent.mkdir(parents=True, exist_ok=True)
    STATE.write_text(json.dumps(state, indent=1))
    save_held(state)
    print(lane, name)
    return name


def storage():
    _, out, _ = az("ml", "workspace", "show", "-n", WS, "-g", RG, "--query", "storage_account", "-o", "tsv")
    account = out.strip().split("/")[-1]
    _, out, _ = az("ml", "datastore", "show", "-n", "workspaceblobstore", "-g", RG, "-w", WS, "--query",
                   "container_name", "-o", "tsv")
    return account, out.strip()


def collect():
    from p16_dispatch import p16_jobs
    jobs = p16_jobs()
    state = load_state()
    if not state:
        return {}
    account, container = storage()
    report = {}
    for lane, st in state.items():
        if st.get("status") == "collected":
            continue
        _, s, _ = az("ml", "job", "show", "-n", st["job"], "-g", RG, "-w", WS, "--query", "status", "-o", "tsv")
        st["status"] = s.strip() or st.get("status")
        for n in st["jobs"]:
            if n in st["collected"]:
                continue
            tmp = ROOT / "runs/aml16/fetch" / n
            shutil.rmtree(tmp, ignore_errors=True)
            tmp.mkdir(parents=True, exist_ok=True)
            code, _, _ = az("storage", "blob", "download", "--account-name", account, "--container-name", container,
                            "--auth-mode", "key", "--name", f"p16/{lane}/{n}/DONE", "--file", str(tmp / "DONE"),
                            "--overwrite", "-o", "none")
            if code != 0 or not (tmp / "DONE").exists():
                continue
            if (tmp / "DONE").read_text().strip() != "0":
                report[n] = f"DONE {(tmp / 'DONE').read_text().strip()}"
                continue
            # one blob at a time: download-batch stops at the mount's zero-length folder blobs ("Not a directory"),
            # which left p16-x1prerl with 2 of its 9 passk_after.json files (found 2027-01-01)
            _, listing, _ = az("storage", "blob", "list", "--account-name", account, "--container-name", container,
                               "--auth-mode", "key", "--prefix", f"p16/{lane}/{n}/", "--num-results", "5000",
                               "--query", "[].{n:name,s:properties.contentLength}", "-o", "json")
            for b in json.loads(listing or "[]"):
                if b["s"] and b["n"].endswith((".json", ".log", ".jsonl", ".md", ".txt")) and "/init_hf/" not in b["n"]:
                    f = tmp / "dl" / b["n"]
                    f.parent.mkdir(parents=True, exist_ok=True)
                    az("storage", "blob", "download", "--account-name", account, "--container-name", container,
                       "--auth-mode", "key", "--name", b["n"], "--file", str(f), "--overwrite", "-o", "none")
            src = tmp / "dl" / "p16" / lane / n
            dest = ROOT / "results/phase16" / jobs[n]["wave"] / n
            shutil.rmtree(dest, ignore_errors=True)
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not src.exists():
                report[n] = "DONE 0 but no files downloaded: not collected"
                continue
            shutil.copytree(src, dest)
            (dest / "DONE").write_text("0\n")
            (dest / "lane.json").write_text(json.dumps({"lane": lane, "aml_job": st["job"], "sha": st["sha"],
                                                        "gpu": "T4 (Azure ML low priority)"}) + "\n")
            st["collected"].append(n)
            report[n] = "collected"
        if all(n in st["collected"] for n in st["jobs"]):
            st["status"] = "collected"
    STATE.write_text(json.dumps(state, indent=1))
    held = save_held(state)
    print(json.dumps({"report": report, "lanes": {k: v["status"] for k, v in state.items()}, "held": len(held)}))
    return report


def locked(fn):
    """Run fn holding runs/aml16/lanes.lock (submit and the watcher's collect both rewrite the lane state)."""
    import fcntl
    STATE.parent.mkdir(parents=True, exist_ok=True)
    with open(STATE.parent / "lanes.lock", "w") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        return fn()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("submit")
    s.add_argument("--lane", required=True)
    s.add_argument("--sha", required=True)
    s.add_argument("--jobs", nargs="+", required=True)
    sub.add_parser("collect")
    a = p.parse_args(argv)
    if a.cmd == "submit":
        locked(lambda: submit(a.lane, a.sha, a.jobs))
    else:
        locked(collect)


if __name__ == "__main__":
    main()
