"""Apply the pre-registered Track N peak-LR rule (configs/stage2/LR_SWEEP_PREREG.md) to the four sweep runs.

    python analysis/lr_pick.py <runs_dir>     # folders n-sweep-lr1e-3-s0, ... each with train_log.csv, eval.jsonl, segment.json

An LR is stable when (1) at most 1% of optimizer steps were non-finite, (2) after warmup no step's training loss
exceeds 1.5x the running minimum, (3, amendment 2026-12-27 01:10 IST) its final full val_mix loss is within the
tolerance of the best among the seed-0 runs that pass clauses 1, 2 and 4 (an unstable run cannot set the bar),
and (4, amendment 2026-12-27 00:20 IST) the mean training loss over the final 20% of the run is not above the mean
over the preceding 20%. Tolerance is 2%, widened to 3x the |seed 0 - seed 1| difference at 1e-3 if that exceeds 2%.
Pick: the largest stable LR. Writes <runs_dir>/lr_pick.json and prints it.
"""
import csv
import json
from pathlib import Path
import sys

SEED0 = {1e-3: "n-sweep-lr1e-3-s0", 2e-3: "n-sweep-lr2e-3-s0", 4e-3: "n-sweep-lr4e-3-s0"}
NOISE = "n-sweep-lr1e-3-s1"
WARMUP_TOKENS = 8_000_000


def load(run):
    with (run / "train_log.csv").open() as f:
        rows = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(f)]
    evals = [json.loads(l) for l in (run / "eval.jsonl").read_text().splitlines() if l.strip()]
    final = [e for e in evals if e.get("final")]
    segment = json.loads((run / "segment.json").read_text())
    config = run / "config.json"
    warmup = json.loads(config.read_text()).get("warmup_tokens", WARMUP_TOKENS) if config.exists() else WARMUP_TOKENS
    return rows, (final[-1] if final else None), segment, warmup


def checks(rows, final, segment, warmup_tokens=WARMUP_TOKENS):
    steps = len(rows)
    nonfinite = segment.get("nonfinite", 0) / max(steps, 1)
    after = [r["loss"] for r in rows if r["tokens"] > warmup_tokens]
    spike, running = False, float("inf")
    for loss in after:
        running = min(running, loss)
        if loss > 1.5 * running:
            spike = True
    n = len(rows)
    last = [r["loss"] for r in rows[int(0.8 * n):]]
    prev = [r["loss"] for r in rows[int(0.6 * n):int(0.8 * n)]]
    drift = bool(last and prev and sum(last) / len(last) > sum(prev) / len(prev))
    return {"steps": steps, "nonfinite_fraction": nonfinite, "rule1_nonfinite_ok": nonfinite <= 0.01,
            "rule2_no_spike": not spike, "rule4_no_upward_drift": not drift,
            "final_val_mix": final.get("val_mix") if final else None, "finished": segment.get("finished")}


def pick(runs_dir):
    runs_dir = Path(runs_dir)
    result = {lr: checks(*load(runs_dir / name)) for lr, name in SEED0.items()}
    noise = checks(*load(runs_dir / NOISE)) if (runs_dir / NOISE).exists() else None
    # Clause 3 bar (amendment 2026-12-27 01:10 IST): only finished runs that pass clauses 1, 2 and 4 set it.
    eligible = [r["final_val_mix"] for r in result.values()
                if r["final_val_mix"] is not None and r["finished"]
                and r["rule1_nonfinite_ok"] and r["rule2_no_spike"] and r["rule4_no_upward_drift"]]
    best = min(eligible) if eligible else None
    tolerance = 0.02
    seed_diff = None
    if noise and noise["final_val_mix"] is not None and result[1e-3]["final_val_mix"] is not None:
        seed_diff = abs(noise["final_val_mix"] - result[1e-3]["final_val_mix"]) / result[1e-3]["final_val_mix"]
        if seed_diff > 0.02:
            tolerance = 3 * seed_diff
    for r in result.values():
        r["rule3_within_tolerance"] = (best is not None and r["final_val_mix"] is not None
                                       and r["final_val_mix"] <= best * (1 + tolerance))
        r["stable"] = all(r[k] for k in ("rule1_nonfinite_ok", "rule2_no_spike", "rule3_within_tolerance",
                                          "rule4_no_upward_drift")) and bool(r["finished"])
    stable = [lr for lr, r in result.items() if r["stable"]]
    out = {"rule": "configs/stage2/LR_SWEEP_PREREG.md incl. amendments 2026-12-27 00:20 and 01:10 IST",
           "tolerance": tolerance, "seed_noise_fraction": seed_diff, "best_final_val_mix": best,
           "bar_set_by": "best final full val_mix among seed-0 runs passing clauses 1, 2 and 4",
           "runs": {f"{lr:g}": r for lr, r in result.items()}, "noise_run": noise,
           "pick": max(stable) if stable else None,
           "action": None if stable else "no LR is stable: rerun the sweep at {5e-4, 1e-3} and report (rule text)"}
    (runs_dir / "lr_pick.json").write_text(json.dumps(out, indent=2) + "\n")
    return out


if __name__ == "__main__":
    print(json.dumps(pick(sys.argv[1]), indent=2))
