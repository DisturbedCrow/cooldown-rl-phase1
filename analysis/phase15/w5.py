"""W5 (PREREG A5.5, A12, A13.1): off-policy updates, k = 4 against k = 1, arms A (3e-5) and B (1e-5), seeds 0-2.

    python -m analysis.phase15.w5 [--log]

k = 4: the W5 runs (results/phase15/w5/rl-p15-w5-n-s<k>-<arm>-k4): pass@1 at step 300 (eval.jsonl) and the on-lane
forgetting measurement loss.json (A12: W1's settings, paired init vs final losses).
k = 1: Phase 1's finals of the same config and seed (results/stage4/sweep/rl-n-s<k>-<arm>): pass@1 at step 300, and
W1's loss.json of the same run (results/phase15/w1/p15-w1-part*/rl-n-s<k>-<arm>/), the same settings (A13.1).
Rule (A5.5): the thesis' prediction holds iff, on all 3 seeds, B's forgetting (delta val_fwe) at k = 4 exceeds its
k = 1 value, (B - A)'s pass@1 at k = 4 is below its k = 1 value, and A's forgetting changes by less than B's.
Writes results/phase15/w5/w5_table.json and analysis/phase15/W5.md; --log only when every input is present.
"""
import argparse
import json
from pathlib import Path

from analysis.phase15 import decide

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results"
ARMS = {"A": "3e-5", "B": "1e-5"}
SEEDS = (0, 1, 2)


def d_val_fwe(loss_path):
    try:
        loss = json.loads(Path(loss_path).read_text())
    except (FileNotFoundError, ValueError):
        return None
    if not loss.get("meta", {}).get("finished", True):
        return None
    pre, post = loss["models"]["pre"]["losses"], loss["models"]["post"]["losses"]
    return post["val_fwe"] - pre["val_fwe"] if "val_fwe" in pre and "val_fwe" in post else None


def pass1_300(run):
    try:
        return decide.curve(run).get(300)
    except FileNotFoundError:
        return None


def point(seed, arm, k):
    lr = ARMS[arm]
    if k == 4:
        run = RES / f"phase15/w5/rl-p15-w5-n-s{seed}-{arm}-lr{lr}-k4"
        loss = run / "loss.json"
    else:
        run = RES / f"stage4/sweep/rl-n-s{seed}-{arm}-lr{lr}"
        found = sorted(RES.glob(f"phase15/w1/p15-w1-part*/rl-n-s{seed}-{arm}-lr{lr}/loss.json"))
        loss = found[0] if found else None
    return {"run": str(run.relative_to(ROOT)), "loss": str(loss.relative_to(ROOT)) if loss else None,
            "pass1_300": pass1_300(run), "d_val_fwe": d_val_fwe(loss) if loss else None}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--log", action="store_true")
    args = p.parse_args(argv)
    seeds = {}
    for s in SEEDS:
        pts = {f"{arm}_k{k}": point(s, arm, k) for arm in ARMS for k in (1, 4)}
        complete = all(v["pass1_300"] is not None and v["d_val_fwe"] is not None for v in pts.values())
        row = {"points": pts, "complete": complete}
        if complete:
            dB = pts["B_k4"]["d_val_fwe"] - pts["B_k1"]["d_val_fwe"]
            dA = pts["A_k4"]["d_val_fwe"] - pts["A_k1"]["d_val_fwe"]
            gap1 = pts["B_k1"]["pass1_300"] - pts["A_k1"]["pass1_300"]
            gap4 = pts["B_k4"]["pass1_300"] - pts["A_k4"]["pass1_300"]
            row.update(B_forgetting_change=dB, A_forgetting_change=dA, gap_k1=gap1, gap_k4=gap4,
                       holds=dB > 0 and gap4 < gap1 and abs(dA) < abs(dB))
        seeds[s] = row
    ready = all(r["complete"] for r in seeds.values())
    outcome = (("prediction holds on all 3 seeds" if all(r["holds"] for r in seeds.values())
                else "prediction does not hold (fails on seed(s) "
                + ", ".join(str(s) for s, r in seeds.items() if not r["holds"]) + ")")
               if ready else "incomplete: " + ", ".join(f"s{s}" for s, r in seeds.items() if not r["complete"]))
    table = {"seeds": seeds, "outcome": outcome}
    out = RES / "phase15/w5"
    (out / "w5_table.json").write_text(json.dumps(table, indent=1) + "\n")
    lines = ["# W5: off-policy updates (k = 4) against on-policy (k = 1), A at 3e-5 and B at 1e-5", "",
             "Rule (A5.5): the prediction holds iff on all 3 seeds B's Δ val_fwe rises from k = 1 to k = 4, (B − A)'s "
             "pass@1 at step 300 falls, and A's forgetting changes by less than B's. Source: "
             "`results/phase15/w5/w5_table.json` (`python -m analysis.phase15.w5`).", "",
             "| seed | A pass@1 k1 → k4 | B pass@1 k1 → k4 | B − A k1 → k4 | A Δ val_fwe k1 → k4 | B Δ val_fwe k1 → k4 | holds |",
             "| --- | --- | --- | --- | --- | --- | --- |"]

    def f(v, fmt):
        return format(v, fmt) if v is not None else "—"
    for s, r in seeds.items():
        P = r["points"]
        lines.append(
            f"| {s} | {f(P['A_k1']['pass1_300'], '.3f')} → {f(P['A_k4']['pass1_300'], '.3f')} "
            f"| {f(P['B_k1']['pass1_300'], '.3f')} → {f(P['B_k4']['pass1_300'], '.3f')} "
            f"| {f(r.get('gap_k1'), '+.3f')} → {f(r.get('gap_k4'), '+.3f')} "
            f"| {f(P['A_k1']['d_val_fwe'], '+.4f')} → {f(P['A_k4']['d_val_fwe'], '+.4f')} "
            f"| {f(P['B_k1']['d_val_fwe'], '+.4f')} → {f(P['B_k4']['d_val_fwe'], '+.4f')} "
            f"| {r['holds'] if r['complete'] else '—'} |")
    lines += ["", f"**Outcome:** {outcome}"]
    (ROOT / "analysis/phase15/W5.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    if args.log:
        if not ready:
            raise SystemExit("W5 is logged once every input is present: not yet")
        decide.log("W5 (A5.5)", {"seeds": list(SEEDS), "arms": ARMS}, table,
                   [v["run"] for r in seeds.values() for v in r["points"].values()])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
