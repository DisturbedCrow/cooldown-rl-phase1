"""R1 with stopping (PREREG A9.2): watch the comparison sets' live curves and stop a set at its saturation step.

    python tools/p15_r1_watch.py [--every 600] [--dry_run]

Sets: configs/phase15/r1_sets.json, {"<set>": {"wave": "w3c", "arms": {"A": [job names, seed order], ...},
"pairs": [["B", "A"], ...]}}. Every round, for every set not yet stopped:
1. each run's eval.jsonl and steps.jsonl are copied from wherever it is (its VM while running, per
   runs/dispatch15/state.json; results/phase15/<wave>/<name>/ when finished) into runs/r1live/<name>/;
2. for every boundary S (300, 600, ..., 1,500) that every run of the set has evaluated and that is not yet decided,
   ``analysis.phase15.decide.r1`` is applied to the curves truncated at S and logged in decisions.jsonl (rule R1);
3. if R1 says the set is saturated at S: for every run, ``results/phase15/<wave>/<name>/r1_stop.json`` is written
   first (the queue then counts the job as done), then its rl.grpo process is stopped on its VM (its step-S
   checkpoint is kept by keep_every=300). The run's small files are copied as usual when its slot ends.
At S = 1,500 a non-saturated set ends by the cap (the runs finish on their own). State: runs/r1live/state.json.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.phase15 import decide as D  # noqa: E402

SETS = ROOT / "configs/phase15/r1_sets.json"
LIVE = ROOT / "runs/r1live"
D15 = ROOT / "runs/dispatch15"
KEY = str(Path.home() / ".ssh/cooldown_probe")
BOUNDARIES = tuple(range(300, 1501, 300))


def ssh(ip, cmd, timeout=60):
    return subprocess.run(["ssh", "-i", KEY, "-o", "ConnectTimeout=15", f"crl@{ip}", cmd], capture_output=True,
                          text=True, timeout=timeout)


AML = ROOT / "runs/aml15/lanes.json"


def where(name, wave):
    """('done', local dir) | ('vm', ip, remote dir) | ('aml', lane, job) | (None,)."""
    done = ROOT / "results/phase15" / wave / name
    if (done / "segment.json").exists():
        return ("done", done)
    if AML.exists():
        for lane, rec in json.loads(AML.read_text()).items():
            if not lane.startswith("_") and name in rec["jobs"]:
                return ("aml", lane, rec["job"])
    state = json.loads((D15 / "state.json").read_text())
    workers = json.loads((D15 / "workers.json").read_text())
    run = state["running"].get(name)
    if not run:
        return (None,)
    vm, _ = run
    work = state.get("work", {}).get(name, [vm, "/home/crl/prerl"])[1]
    return ("vm", workers[vm]["ip"], f"{work}/rl/{name}", vm)


def pull(name, wave):
    w = where(name, wave)
    dest = LIVE / name
    dest.mkdir(parents=True, exist_ok=True)
    if w[0] == "done":
        for f in ("eval.jsonl", "steps.jsonl"):
            if (w[1] / f).exists():
                (dest / f).write_bytes((w[1] / f).read_bytes())
        return w
    if w[0] == "aml":
        subprocess.run([sys.executable, str(ROOT / "tools/p15_aml_lane.py"), "pull", "--lane", w[1], "--name", name,
                        "--dest", str(dest)], capture_output=True, timeout=300)
        return w
    if w[0] == "vm":
        subprocess.run(["scp", "-q", "-i", KEY, "-o", "ConnectTimeout=15", f"crl@{w[1]}:{w[2]}/eval.jsonl",
                        f"crl@{w[1]}:{w[2]}/steps.jsonl", str(dest)], capture_output=True, timeout=120)
    return w


def truncated(name, S):
    """A copy of the run's curves up to step S (R1 at S uses only data up to S)."""
    src, dst = LIVE / name, LIVE / "_at" / str(S) / name
    dst.mkdir(parents=True, exist_ok=True)
    for f in ("eval.jsonl", "steps.jsonl"):
        rows = D.read_jsonl(src / f)
        (dst / f).write_text("".join(json.dumps(r) + "\n" for r in rows if int(r["step"]) <= S))
    return str(dst)


def stop_set(spec, S, decision, dry_run):
    stopped = []
    for names in spec["arms"].values():
        for name in names:
            marker = ROOT / "results/phase15" / spec["wave"] / name / "r1_stop.json"
            marker.parent.mkdir(parents=True, exist_ok=True)
            marker.write_text(json.dumps({"saturation_step": S, "set": spec["name"], "decided": decision["time"],
                                          "rule": "PREREG R1 with stopping (A9.2)"}) + "\n")
            w = where(name, spec["wave"])
            if w[0] == "vm" and not dry_run:
                # "[/]home/..." matches the run's rl.grpo command line but not this ssh shell's own (the leak-scan lesson)
                pat = f"--out [{w[2][0]}]{w[2][1:]}( |$)"
                ssh(w[1], f"pkill -TERM -f -- '{pat}'; sleep 20; pgrep -af -- '{pat}' | head -2; true")
                subprocess.run(["scp", "-q", "-i", KEY, "-o", "ConnectTimeout=15",
                                *[f"crl@{w[1]}:{w[2]}/{f}" for f in ("config.json", "eval.jsonl", "steps.jsonl",
                                                                         "rollouts.jsonl")], str(marker.parent)],
                               capture_output=True, timeout=180)
            if w[0] == "aml" and not dry_run:  # one W3c run per AML lane: cancel the lane's job (step S is synced)
                subprocess.run(["az", "ml", "job", "cancel", "-n", w[2], "-g", "rg-cooldown-rl-scus", "-w",
                                "cooldown-p15-ws"], capture_output=True, timeout=300)
            stopped.append([name, w[0]])
    return stopped


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--every", type=float, default=600)
    p.add_argument("--dry_run", action="store_true")
    p.add_argument("--once", action="store_true")
    args = p.parse_args(argv)
    state_path = LIVE / "state.json"
    LIVE.mkdir(parents=True, exist_ok=True)
    state = json.loads(state_path.read_text()) if state_path.exists() else {}
    while True:
        sets = json.loads(SETS.read_text()) if SETS.exists() else {}
        for set_name, spec in sets.items():
            spec = {"name": set_name, **spec}
            st = state.setdefault(set_name, {"decided": [], "stopped": None})
            if st["stopped"]:
                continue
            names = [n for ns in spec["arms"].values() for n in ns]
            for n in names:
                pull(n, spec["wave"])
            reached = min((max((int(r["step"]) for r in D.read_jsonl(LIVE / n / "eval.jsonl")), default=0)
                           for n in names), default=0)
            for S in BOUNDARIES:
                if S > reached or S in st["decided"]:
                    continue
                at = {"name": set_name, "arms": {a: [truncated(n, S) for n in ns] for a, ns in spec["arms"].items()},
                      "pairs": spec["pairs"]}
                result = D.r1(at, S)
                row = D.log("R1", {"set": set_name, "boundary": S, "runs": names}, result, names)
                st["decided"].append(S)
                print(json.dumps({"set": set_name, "S": S, "outcome": result["outcome"]}), flush=True)
                if result["saturated"]:
                    st["stopped"] = {"S": S, "runs": stop_set(spec, S, row, args.dry_run)}
                    break
                if S >= D.CAP:
                    st["stopped"] = {"S": S, "runs": "cap reached: runs end on their own"}
            state_path.write_text(json.dumps(state, indent=1))
        if args.once:
            return state
        time.sleep(args.every)


if __name__ == "__main__":
    main()
