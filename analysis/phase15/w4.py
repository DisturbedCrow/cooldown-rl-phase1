"""W4 four-way table (prompt W8.1): method (RL, SFT) x task set (in-distribution, OOD), on the B - C contrast.

    python -m analysis.phase15.w4

RL x in-distribution: W1, each arm at its RL pick (B 1e-5, C 3e-5), paired by pretraining seed (Δ val_fwe, final pass@1).
SFT x in-distribution: G3's logged result (W2 at the R8 picks): B - C forgetting at matched accuracy and at step 300,
gain. SFT x OOD: A18.3's logged result (W4 SFT on gcd 2 + base 4, exploratory). RL x OOD: not run (R4 kept no OOD
kind; A17). Writes results/phase15/w4/w4_table.json and analysis/phase15/W4.md.
"""
import json
from pathlib import Path
import statistics

from analysis.phase15 import g2 as G2

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results/phase15"


def latest(rule_prefix):
    rows = [json.loads(l) for l in (RES / "decisions.jsonl").read_text().splitlines() if l.strip()]
    hits = [r for r in rows if r["rule"].startswith(rule_prefix)]
    return hits[-1] if hits else None


def ms(xs):
    return {"mean": statistics.fmean(xs), "sd": statistics.stdev(xs) if len(xs) > 1 else None, "n": len(xs), "per_seed": xs}


def main():
    recs = [r for r in G2.rows(RES / "w1") if r.get("set") == "n"]
    by = {(r["arm"], r["lr"], r["seed"]): r for r in recs}
    rl = {}
    for q, key in (("forget", "d_val_fwe"), ("pass1", "after_pass1")):
        d = [by[("B", 1e-5, s)][key] - by[("C", 3e-5, s)][key] for s in (0, 1, 2)
             if ("B", 1e-5, s) in by and ("C", 3e-5, s) in by and key in by[("B", 1e-5, s)] and key in by[("C", 3e-5, s)]]
        rl[q] = ms(d) if d else None
    g3, a183 = latest("G3"), latest("A18.3")
    table = {
        "RL x in-distribution": {"forget_B_minus_C": rl["forget"], "final_pass1_B_minus_C": rl["pass1"],
                                 "source": "W1 at the RL picks (B 1e-5, C 3e-5), paired by seed"},
        "SFT x in-distribution": {"forget_B_minus_C_matched": g3["result"]["forget_B_minus_C_matched"],
                                  "forget_B_minus_C_300": g3["result"]["forget_B_minus_C_steps300"],
                                  "gain_B_minus_C": g3["result"]["gain_B_minus_C"], "source": "G3 (W2 at the R8 picks)"} if g3 else None,
        "SFT x OOD": {"forget_B_minus_C_matched": a183["result"]["forget_matched_B_minus_C"],
                      "forget_B_minus_C_300": a183["result"]["forget_300_B_minus_C"],
                      "gain_B_minus_C": a183["result"]["gain_B_minus_C"], "source": "A18.3 (W4 SFT, exploratory)"} if a183 else None,
        "RL x OOD": "not run: R4 kept no OOD kind (A's pass@64 < 0.10 at every size; A17), so G5 is not evaluable at 81M",
    }
    (RES / "w4").mkdir(exist_ok=True)
    (RES / "w4/w4_table.json").write_text(json.dumps(table, indent=1) + "\n")
    f = lambda d, nd=4: (f"{d['mean']:+.{nd}f} ± {d['sd']:.{nd}f}" if d and d.get("sd") is not None else
                         (f"{d['mean']:+.{nd}f}" if d else "—"))
    L = ["# W4: the four-way table (method × task set), contrast B − C", "",
         "B − C differences paired by pretraining seed (mean ± sd over seeds 0–2). Forgetting = Δ val_fwe (nats); "
         "gain = in-distribution pass@1 change over the run. Source: `results/phase15/w4/w4_table.json` "
         "(`python -m analysis.phase15.w4`).", "",
         "| method | task set | B − C forgetting | B − C forgetting at matched accuracy | B − C gain or final pass@1 | source |",
         "| --- | --- | --- | --- | --- | --- |"]
    r = table["RL x in-distribution"]
    L.append(f"| RL | in-distribution | {f(r['forget_B_minus_C'])} | — | final pass@1 {f(r['final_pass1_B_minus_C'], 3)} | {r['source']} |")
    for key, label in (("SFT x in-distribution", ("SFT", "in-distribution")), ("SFT x OOD", ("SFT", "OOD (gcd 2 + base 4)"))):
        r = table[key]
        if r:
            L.append(f"| {label[0]} | {label[1]} | {f(r['forget_B_minus_C_300'])} (step 300) | {f(r['forget_B_minus_C_matched'])} "
                     f"| gain {f(r['gain_B_minus_C'], 3)} | {r['source']} |")
    L.append(f"| RL | OOD | not run | — | — | {table['RL x OOD']} |")
    (ROOT / "analysis/phase15/W4.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
