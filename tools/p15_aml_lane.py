"""Phase 1.5 lanes on the Azure ML low-priority T4 cluster (PREREG A14): the Colab lane runner on an AML node.

    python tools/p15_aml_lane.py submit --lane aml1 --sha <commit> --jobs '<json list>'   # one AML job = one lane
    python tools/p15_aml_lane.py logs --lane aml1                                       # std_log -> runs/aml15/
    python tools/p15_aml_lane.py pull --lane aml1 --name <run> --dest <dir>             # live eval/steps of a run

Node: Standard_NC4as_T4_v3 (the GPU type of the Azure T4 VMs), driver 550 + CUDA 13 forward compatibility from the
official nvidia/cuda:13.0.0-base-ubuntu24.04 image (probe 2026-12-29 02:38: torch 2.14.0+cu130, Python 3.12.3).
Software = every lane's: vLLM 0.35.0, transformers 5.25.1, the repository at --sha. The lane runs tools/colab_rl.py
on a local work folder; every 5 minutes its small files, and each 300-step checkpoint once written, are copied to
the job's output folder (workspace blob storage, ``p15/<lane>/``), and a restarted (preempted) job first copies them
back, so it resumes from its newest synced checkpoint. Finished runs print @@RESULT lines (tools/colab_collect.py).
"""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
RG, WS, COMPUTE = "rg-cooldown-rl-scus", "cooldown-p15-ws", "t4-lp"
STATE = ROOT / "runs/aml15/lanes.json"
IMAGE = "docker.io/nvidia/cuda:13.0.0-base-ubuntu24.04"

SCRIPT = r'''set -u
export LD_LIBRARY_PATH=/usr/local/cuda/compat:${LD_LIBRARY_PATH:-}
OUT="$1"; SHA="$2"; JOBS_B64="$3"
W="${4:-/tmp/prerl}"; mkdir -p $W/rl "$OUT/rl"   # Phase 1.6 A39: /content/p16 for runs resumed from Colab segments
cp -r "$OUT/rl/." $W/rl/ 2>/dev/null || true          # a restarted (preempted) job resumes from what was synced
rm -rf $W/rl/*/init_hf                                   # the converted init is rebuilt, never restored half-copied
apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq python3-venv python3-dev build-essential git rsync > /dev/null  # triton compiles a C helper at vLLM start
python3 -m venv /tmp/v && . /tmp/v/bin/activate && pip install -q vllm==0.35.0 transformers==5.25.1 2>&1 | tail -1
git clone -q https://github.com/DisturbedCrow/cooldown-rl-phase1 /tmp/code && cd /tmp/code && git checkout -q "$SHA"
nvidia-smi --query-gpu=name,driver_version --format=csv
sync_out() {
  rsync -a --exclude='init_hf/' --include='*/' --include='*.json' --include='*.jsonl' --include='*.csv' --include='*.log' --exclude='*' $W/rl/ "$OUT/rl/"
  for d in $W/rl/*/checkpoints/step_*; do
    [ -d "$d" ] || continue; s=$(basename $d | sed 's/step_0*//')
    case "$s" in ''|*[!0-9]*) continue;; esac           # step_000500.tmp (being written): not a checkpoint yet
    if [ $((s % 300)) -eq 0 ] || [ -f "$(dirname $(dirname $d))/segment.json" ]; then
      rel=${d#$W/rl/}; [ -f "$OUT/rl/$rel/.synced" ] || { mkdir -p "$OUT/rl/$rel" && rsync -a "$d/" "$OUT/rl/$rel/" && touch "$OUT/rl/$rel/.synced"; }
    fi
  done
}
( while true; do sleep 300; sync_out; done ) &
SYNC=$!
JOBS_JSON="$(echo $JOBS_B64 | base64 -d)"
if python3 -c "import json,sys; d=json.loads(sys.argv[1]); sys.exit(0 if isinstance(d, dict) and 'prerl' in d else 1)" "$JOBS_JSON"; then
  # {"prerl": [[args...], ...]}: Phase 1's pre-RL measurements (tools/colab_prerl.py; @@RESULT lines in this log)
  rc=0
  while IFS= read -r line; do
    eval "PRERL_WORK=$W PYTHONPATH=/tmp/code python tools/colab_prerl.py $line" || rc=$?
  done < <(python3 -c "import json,shlex,sys; [print(' '.join(shlex.quote(a) for a in x)) for x in json.loads(sys.argv[1])['prerl']]" "$JOBS_JSON")
else
  [ -f tools/p16_hub_seed.py ] && PYTHONPATH=/tmp/code python tools/p16_hub_seed.py --jobs "$JOBS_JSON" --work $W  # Phase 1.6 P3.2
  PYTHONPATH=/tmp/code python tools/colab_rl.py --jobs "$JOBS_JSON" --work $W --max_minutes 1400
  rc=$?
fi
kill $SYNC; sync_out
exit $rc
'''


def az(*args, timeout=600):
    r = subprocess.run(["az", *args], capture_output=True, text=True, timeout=timeout)
    return r.returncode, r.stdout, r.stderr


def submit(lane, sha, jobs, work=None):
    import base64
    b64 = base64.b64encode(json.dumps(jobs).encode()).decode()
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "lane.sh").write_text(SCRIPT)
        yml = f"""$schema: https://azuremlschemas.azureedge.net/latest/commandJob.schema.json
display_name: p15-{lane}
experiment_name: cooldown-p15
code: .
command: bash lane.sh ${{{{outputs.work}}}} {sha} {b64}{(" " + work) if work else ""}
outputs:
  work:
    type: uri_folder
    mode: rw_mount
    path: azureml://datastores/workspaceblobstore/paths/p15/{lane}/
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
    STATE.parent.mkdir(parents=True, exist_ok=True)
    state = json.loads(STATE.read_text()) if STATE.exists() else {}
    state[lane] = {"job": name, "sha": sha,
                   "jobs": [" ".join(a) for a in jobs["prerl"]] if isinstance(jobs, dict) else [j["name"] for j in jobs]}
    STATE.write_text(json.dumps(state, indent=1))
    print(lane, name)
    return name


def logs(lane):
    state = json.loads(STATE.read_text())
    dest = ROOT / "runs/aml15" / lane
    subprocess.run(["rm", "-rf", str(dest)])
    az("ml", "job", "download", "-n", state[lane]["job"], "-g", RG, "-w", WS, "--download-path", str(dest))
    texts = [p.read_text(errors="replace") for p in dest.rglob("std_log*.txt")]
    out = ROOT / f"runs/watch/colab_{lane}.txt"  # tools/colab_collect.py reads it (runs/watch/colab15_collect.sh)
    out.write_text("\n".join(texts))
    code, st, _ = az("ml", "job", "show", "-n", state[lane]["job"], "-g", RG, "-w", WS, "--query", "status", "-o", "tsv")
    print(lane, state[lane]["job"], st.strip(), f"{sum(t.count('@@RESULT') for t in texts)} results")
    return st.strip()


def storage():
    code, out, _ = az("ml", "workspace", "show", "-n", WS, "-g", RG, "--query", "storage_account", "-o", "tsv")
    account = out.strip().split("/")[-1]
    code, out, _ = az("ml", "datastore", "show", "-n", "workspaceblobstore", "-g", RG, "-w", WS, "--query",
                      "container_name", "-o", "tsv")
    return account, out.strip()


def pull(lane, name, dest):
    account, container = storage()
    Path(dest).mkdir(parents=True, exist_ok=True)
    for f in ("eval.jsonl", "steps.jsonl", "config.json", "segment.json"):
        az("storage", "blob", "download", "--account-name", account, "--container-name", container, "--auth-mode", "key",
           "--name", f"p15/{lane}/rl/{name}/{f}", "--file", str(Path(dest) / f), "--overwrite", "-o", "none")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("submit"); s.add_argument("--lane", required=True); s.add_argument("--sha", required=True)
    s.add_argument("--jobs", required=True)
    s.add_argument("--work", default=None, help="the node's work folder (default /tmp/prerl); the run's init path is in its identity")
    l = sub.add_parser("logs"); l.add_argument("--lane", required=True)
    q = sub.add_parser("pull"); q.add_argument("--lane", required=True); q.add_argument("--name", required=True)
    q.add_argument("--dest", required=True)
    a = p.parse_args(argv)
    if a.cmd == "submit":
        submit(a.lane, a.sha, json.loads(a.jobs), a.work)
    elif a.cmd == "logs":
        logs(a.lane)
    else:
        pull(a.lane, a.name, a.dest)


if __name__ == "__main__":
    main()
