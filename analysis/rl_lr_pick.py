"""Apply configs/stage4/RL_LR_PREREG.md mechanically to finished sweep runs (Stage 4 wave 1).

    python analysis/rl_lr_pick.py runs/<sweep outputs>... [--out results/stage4/rl_lr_pick.json]

Each argument is a folder searched recursively for run folders named ``rl-n-s<seed>-<arm>-lr<lr>`` holding
segment.json, eval.jsonl and steps.jsonl (the Kaggle outputs of the sweep kernels).

Rule (verbatim from the pre-registration):
- a run **counts** if it reaches step 300 with at most 1% of steps skipped for non-finite values;
- for each of A and B separately the best RL LR is the LR with the highest **mean over seeds of pass@1 at T = 1.0 at
  step 300**; only LRs with all three seeds counted are eligible; no tie-break (the full table is reported);
- if no LR is eligible for an arm: stop and report to the human.

Output: one JSON with every run's row (seed, arm, lr, counted, reason, step-0/step-300 pass@1, pass@8, greedy, Δ,
headroom-normalised Δ (labelled not pre-registered), skipped, steps, seconds/step), the per-arm, per-LR means, the
pick per arm (or null with the reason), and the per-seed paired B − A differences at each LR.
"""
import argparse
import json
from pathlib import Path
import re
import statistics

RUN = re.compile(r"rl-n-s(?P<seed>\d)-(?P<arm>[A-Za-z0-9]+)-lr(?P<lr>[0-9.e-]+)$")
STEPS = 300
MAX_SKIPPED_FRAC = 0.01
SEEDS = (0, 1, 2)


def read_jsonl(path):
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()] if Path(path).exists() else []


def run_row(folder):
    m = RUN.match(folder.name)
    seg = json.loads((folder / "segment.json").read_text()) if (folder / "segment.json").exists() else {}
    evals = {e["step"]: e for e in read_jsonl(folder / "eval.jsonl")}
    steps = read_jsonl(folder / "steps.jsonl")
    last = seg.get("step", max((s["step"] for s in steps), default=0))
    skipped = seg.get("skipped", sum(s.get("skipped", 0) for s in steps))
    reasons = []
    if last < STEPS:
        reasons.append(f"reached step {last} < {STEPS}")
    if skipped > MAX_SKIPPED_FRAC * STEPS:
        reasons.append(f"{skipped} skipped steps > 1% of {STEPS}")
    if STEPS not in evals:
        reasons.append("no step-300 eval")
    e0, e1 = evals.get(0), evals.get(STEPS)
    row = {"run": folder.name, "seed": int(m["seed"]), "arm": m["arm"], "lr": float(m["lr"]), "counted": not reasons,
           "reason": "; ".join(reasons) or None, "steps": last, "skipped": skipped,
           "seconds_per_step": statistics.fmean(s["step_s"] for s in steps if s.get("step_s")) if steps else None}
    for tag, e in (("0", e0), ("300", e1)):
        for k in ("pass1", "pass8", "pass1_greedy"):
            row[f"{k}_{tag}"] = e[k] if e else None
    if e0 and e1:
        row["delta_pass1"] = e1["pass1"] - e0["pass1"]
        row["headroom_norm_gain"] = (e1["pass1"] - e0["pass1"]) / (1 - e0["pass1"]) if e0["pass1"] < 1 else None
    for key in ("kl", "entropy"):
        vals = [s[key] for s in steps if s.get("step") == last and s.get(key) is not None]
        row[f"final_{key}"] = vals[-1] if vals else None
    zero = [s["zero_adv_group_frac"] for s in steps if s.get("zero_adv_group_frac") is not None]
    row["mean_mixed_group_frac"] = 1 - statistics.fmean(zero) if zero else None
    return row


def find_runs(roots):
    found = {}
    for root in roots:
        for seg in Path(root).rglob("segment.json"):
            folder = seg.parent
            if RUN.match(folder.name):
                row = run_row(folder)
                old = found.get(folder.name)
                if old is None or row["steps"] > old["steps"]:  # a later segment of the same run supersedes
                    found[folder.name] = row
    return sorted(found.values(), key=lambda r: (r["arm"], r["lr"], r["seed"]))


def pick(rows, arms=("A", "B"), seeds=SEEDS):
    out = {"rule": "configs/stage4/RL_LR_PREREG.md", "runs": rows, "by_arm": {}, "paired_B_minus_A": {}}
    for arm in arms:
        lrs = sorted({r["lr"] for r in rows if r["arm"] == arm})
        table = []
        for lr in lrs:
            rs = [r for r in rows if r["arm"] == arm and r["lr"] == lr]
            counted = sorted(r["seed"] for r in rs if r["counted"])
            eligible = counted == sorted(seeds)
            vals = [r["pass1_300"] for r in rs if r["counted"]]
            table.append({"lr": lr, "seeds_counted": counted, "eligible": eligible,
                          "mean_pass1_300": statistics.fmean(vals) if vals else None,
                          "std_pass1_300": statistics.stdev(vals) if len(vals) > 1 else None})
        ok = [t for t in table if t["eligible"]]
        best = max(ok, key=lambda t: t["mean_pass1_300"]) if ok else None
        ties = [t["lr"] for t in ok if best and t is not best and t["mean_pass1_300"] == best["mean_pass1_300"]]
        out["by_arm"][arm] = {"table": table, "pick": best["lr"] if best else None,
                              "reason": None if best else "no LR has all three seeds counted: stop and report",
                              "exact_ties": ties}
    for lr in sorted({r["lr"] for r in rows}):
        diffs = []
        for s in seeds:
            a = next((r for r in rows if r["arm"] == "A" and r["lr"] == lr and r["seed"] == s), None)
            b = next((r for r in rows if r["arm"] == "B" and r["lr"] == lr and r["seed"] == s), None)
            if a and b and a.get("delta_pass1") is not None and b.get("delta_pass1") is not None:
                diffs.append({"seed": s, "B_minus_A_pass1_300": b["pass1_300"] - a["pass1_300"],
                              "B_minus_A_delta": b["delta_pass1"] - a["delta_pass1"]})
        if diffs:
            d = [x["B_minus_A_delta"] for x in diffs]
            out["paired_B_minus_A"][str(lr)] = {"per_seed": diffs, "mean_delta_diff": statistics.fmean(d),
                                                "std_delta_diff": statistics.stdev(d) if len(d) > 1 else None}
    return out


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("roots", nargs="+")
    p.add_argument("--out")
    args = p.parse_args(argv)
    result = pick(find_runs(args.roots))
    text = json.dumps(result, indent=1)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text + "\n")
    print(json.dumps({arm: v["pick"] for arm, v in result["by_arm"].items()}))
    return result


if __name__ == "__main__":
    main()
