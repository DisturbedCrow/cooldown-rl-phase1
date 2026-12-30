"""Phase 1.6 rule applications (PREREG R11 and its k = 16 clause); every one appended to results/phase16/decisions.jsonl.

    python -m analysis.phase16.decide16 [--dry_run]

R11 (operational definition in configs/phase16/PREREG.md): a finished P1.2 k-run is **collapsed** iff (mean
``entropy`` over steps 251-300 < 0.005 and eval ``pass1`` at step 300 < its step-0 ``pass1`` - 0.10), or any step has a
null/non-finite ``loss`` or ``grad_norm`` or ``skipped`` > 0. Applied once per run (a run already in the log is not
re-logged). The k = 16 clause is applied once, when all six k = 8 runs are finished: for an arm whose k = 8 runs
collapse on <= 1 of 3 seeds, k = 16 x seeds 0-2 is added (``configs/phase16/jobs/23_p12b_k16.json``); for an arm with
>= 2 collapsed seeds nothing is added ("breaks at k = 8").
"""
import argparse
import json
import math
from pathlib import Path
import statistics
import time

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results/phase16"
LOG = RES / "decisions.jsonl"
JOBS = ROOT / "configs/phase16/jobs"


def read_jsonl(path):
    rows = []
    p = Path(path)
    if p.exists():
        for line in p.read_text().splitlines():
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return rows


def logged(rule, run=None):
    for r in read_jsonl(LOG):
        if r.get("rule") == rule and (run is None or run in (r.get("runs_affected") or [])):
            return True
    return False


def log(rule, inputs, outcome, runs, result=None):
    LOG.parent.mkdir(parents=True, exist_ok=True)
    row = {"time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "rule": rule, "inputs": inputs, "outcome": outcome,
           "result": result, "runs_affected": runs}
    with LOG.open("a") as f:
        f.write(json.dumps(row) + "\n")
    return row


def finished(run_dir):
    seg = Path(run_dir) / "segment.json"
    try:
        return seg.exists() and json.loads(seg.read_text()).get("finished", False)
    except json.JSONDecodeError:
        return False


def r11(run_dir, last=(251, 300)):
    steps = read_jsonl(Path(run_dir) / "steps.jsonl")
    ev = {int(r["step"]): r["pass1"] for r in read_jsonl(Path(run_dir) / "eval.jsonl")}
    window = [r["entropy"] for r in steps if last[0] <= r["step"] <= last[1] and r.get("entropy") is not None]
    ent = statistics.fmean(window) if window else None
    bad = [r["step"] for r in steps if r.get("loss") is None or r.get("grad_norm") is None
           or not math.isfinite(r["loss"]) or not math.isfinite(r["grad_norm"]) or (r.get("skipped") or 0) > 0]
    p0, p300 = ev.get(0), ev.get(last[1])
    low_entropy = ent is not None and ent < 0.005
    dropped = p0 is not None and p300 is not None and p300 < p0 - 0.10
    collapsed = (low_entropy and dropped) or bool(bad)
    return {"run": Path(run_dir).name, "entropy_mean_251_300": ent, "pass1_step0": p0, "pass1_step300": p300,
            "clause_entropy_below_0.005": low_entropy, "clause_pass1_drop_over_0.10": dropped,
            "nonfinite_or_skipped_steps": bad[:20], "n_nonfinite_or_skipped": len(bad), "collapsed": collapsed}


def k16_jobs(arm):
    from tools.p16_make_jobs import SMOKE12, TC, init_of
    return [{"name": f"rl-p16-k-n-s{s}-{arm}-lr3e-5-k16", "wave": "k", "part": 1, "init": init_of(s, arm), "lr": 3e-5,
             "task_config": TC, "gpu": None, "args": ["--set", "updates_per_batch=16"], "post_measure": True,
             "after": [SMOKE12]} for s in (0, 1, 2)]


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--dry_run", action="store_true")
    args = p.parse_args(argv)
    out = {"r11": [], "k16": None}
    for d in sorted((RES / "k").glob("rl-p16-k-*")):
        if not finished(d):
            continue
        r = r11(d)
        out["r11"].append(r)
        if not args.dry_run and not logged("R11", r["run"]):
            log("R11", {"run": r["run"], "rule": "entropy mean 251-300 < 0.005 and pass1(300) < pass1(0) - 0.10, "
                        "or a non-finite/skipped step"}, "collapsed" if r["collapsed"] else "healthy", [r["run"]], r)
    k8 = {a: [RES / "k" / f"rl-p16-k-n-s{s}-{a}-lr3e-5-k8" for s in (0, 1, 2)] for a in ("A", "B")}
    if all(finished(d) for ds in k8.values() for d in ds) and not logged("R11-k16"):
        decision, added = {}, []
        for arm, ds in k8.items():
            n = sum(r11(d)["collapsed"] for d in ds)
            decision[arm] = {"k8_collapsed_seeds": n, "outcome": "add k = 16" if n <= 1 else "breaks at k = 8"}
            if n <= 1:
                added += k16_jobs(arm)
        out["k16"] = decision
        if not args.dry_run:
            if added:
                (JOBS / "23_p12b_k16.json").write_text(json.dumps(added, indent=1) + "\n")
            log("R11-k16", {"k8_runs": [d.name for ds in k8.values() for d in ds]}, json.dumps(decision),
                [j["name"] for j in added], decision)
    print(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(ROOT))
    main()
