"""Every Phase 1.5 run (and Phase 1's Stage 4 RL runs it reuses: sweep, wave2, azure, colab, kl) in one table, from the committed per-run logs.

    .venv/bin/python -m analysis.phase15.run_table   # -> results/phase15/review/runs.json, runs.csv

One row per run directory that has an eval.jsonl: wave, method (SFT/RL), track, pretraining seed, arm, LR, the
SFT/RL replicate suffix, the last eval step, pass@1 at step 0 and at the last step, pass@8 at the last step, the
update norm ‖θ_t − θ_0‖ and KL at the last step (SFT: eval.jsonl; RL: steps.jsonl), and the forgetting Δ val_fwe /
Δ val_mix with where it came from (SFT: the run's own eval.jsonl, last − first; RL: W1's table, a W1b/W1c
measurement, or the run's own post-measure loss.json). Nothing is computed beyond these differences.
"""
import csv
import json
from pathlib import Path
import re

from analysis.phase15 import decide as D

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results/phase15"
OUT = RES / "review"
NAME = re.compile(r"-(n|s)-(?:s(\d)-)?([A-Za-z0-9′]+)-lr(\d+(?:\.\d+)?e-\d+|0\.\d+)(-.+)?$")
FIELDS = ["wave", "run", "method", "track", "seed", "arm", "lr", "suffix", "last_step", "pass1_0", "pass1_last",
          "pass8_last", "update_norm_last", "kl_last", "d_val_fwe", "d_val_mix", "forgetting_source"]


def loss_delta(path, key):
    try:
        d = json.loads(Path(path).read_text())
        return d["models"]["post"]["losses"][key] - d["models"]["pre"]["losses"][key]
    except (KeyError, TypeError, ValueError, FileNotFoundError):
        return None


def rl_measurements():
    """run name -> (Δ val_fwe, Δ val_mix, source), later sources overriding earlier ones only when they have a value."""
    out = {}
    t = RES / "w1/w1_table.json"
    if t.exists():
        for r in json.loads(t.read_text())["runs"]:
            if r.get("d_val_fwe") is not None:
                out[r["run"]] = (r["d_val_fwe"], r.get("d_val_mix"), "results/phase15/w1/w1_table.json")
    for f in sorted(list(RES.glob("w1b/*/*/loss.json")) + list(RES.glob("w1c/*/*/loss.json"))):
        fwe = loss_delta(f, "val_fwe")
        if fwe is not None:
            out[f.parent.name] = (fwe, loss_delta(f, "val_mix"), str(f.relative_to(ROOT)))
    for f in sorted(RES.glob("*/*/loss.json")):  # a lane's own post-measure (w3a Colab, w5, w6m, ...)
        fwe = loss_delta(f, "val_fwe")
        if fwe is not None and f.parent.name not in out:
            out[f.parent.name] = (fwe, loss_delta(f, "val_mix"), str(f.relative_to(ROOT)))
    return out


def run_dirs():
    stage4 = [ROOT / "results/stage4" / w for w in ("sweep", "wave2", "azure", "colab", "kl")]
    for ev in sorted(RES.glob("*/*/eval.jsonl")) + sorted(RES.glob("*/*/run/eval.jsonl")) + \
            [e for w in stage4 for e in sorted(w.glob("*/eval.jsonl"))]:
        d = ev.parent.parent if ev.parent.name == "run" else ev.parent
        yield d, ev


def row_for(d, ev, meas):
    name = d.name
    m = NAME.search(name)
    if not m:
        return None
    rows = D.read_jsonl(ev)
    if not rows:
        return None
    sft = name.startswith("p15-") and ev.parent.name == "run"
    wave = d.parent.name if d.parent.parent.name == "phase15" else f"stage4/{d.parent.name}"
    last = rows[-1]
    r = {"wave": wave, "run": name, "method": "SFT" if sft else "RL", "track": m.group(1).upper(),
         "seed": int(m.group(2)) if m.group(2) else 0, "arm": m.group(3), "lr": m.group(4),
         "suffix": (m.group(5) or "").lstrip("-"), "last_step": last["step"], "pass1_0": rows[0].get("pass1"),
         "pass1_last": last.get("pass1"), "pass8_last": last.get("pass8")}
    if sft:
        r["update_norm_last"], r["kl_last"] = last.get("update_norm"), last.get("kl_exact")
        if "loss_val_fwe" in last and "loss_val_fwe" in rows[0]:
            r["d_val_fwe"] = last["loss_val_fwe"] - rows[0]["loss_val_fwe"]
            r["d_val_mix"] = last.get("loss_val_mix", 0) - rows[0].get("loss_val_mix", 0) if "loss_val_mix" in last else None
            r["forgetting_source"] = str(ev.relative_to(ROOT))
    else:
        st = ev.parent / "steps.jsonl"
        if st.exists():
            srows = [x for x in D.read_jsonl(st) if "update_norm" in x]
            if srows:
                r["update_norm_last"], r["kl_last"] = srows[-1]["update_norm"], srows[-1].get("kl")
        if name in meas:
            r["d_val_fwe"], r["d_val_mix"], r["forgetting_source"] = meas[name]
    return r


def main():
    meas = rl_measurements()
    rows, seen = [], set()
    for d, ev in run_dirs():
        r = row_for(d, ev, meas)
        if r and r["run"] not in seen:  # a Stage 4 run kept in two folders is listed once (first folder)
            seen.add(r["run"])
            rows.append({k: r.get(k) for k in FIELDS})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "runs.json").write_text(json.dumps(rows, indent=1) + "\n")
    with open(OUT / "runs.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    n = {m: sum(r["method"] == m for r in rows) for m in ("SFT", "RL")}
    print(f"{len(rows)} runs ({n['SFT']} SFT, {n['RL']} RL) -> {OUT.relative_to(ROOT)}/runs.json, runs.csv")


if __name__ == "__main__":
    main()
