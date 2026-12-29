"""W1 tables and gate G2 (PREREG: gate text verbatim; operational definitions A3.8).

    python -m analysis.phase15.g2 [--w1 results/phase15/w1] [--log]

Reads every W1 item (``<part>/<run>/loss.json``, ``passk/passk_after.json``, ``trace.json``) and writes
``results/phase15/w1/w1_table.json`` and ``analysis/phase15/W1.md``:
- per run: Δ = post − pre of the val_fwe, val_mix and tasks losses (paired on identical tokens), pass@1/8/64 after RL
  and the pre-RL pass@64 (``results/stage3/passk-colab/``, the same 512 problems × 64 samples), exact KL(π‖π0);
- per (task set, arm, LR): seed mean ± sd (n − 1) of every quantity;
- **G2** on the main task set, arms A, B, C, D at their picks (A 3e-5, B 1e-5, C 3e-5, D 3e-5): pass iff every arm's
  mean Δ val_fwe < 0.02 nats and, for every pair, |mean Δ_X − mean Δ_Y| ≤ 2 √((s_X² + s_Y²)/2).
"""
import argparse
import json
import math
from pathlib import Path
import re
import statistics
import time

ROOT = Path(__file__).resolve().parents[2]
PICKS = {"A": 3e-5, "B": 1e-5, "C": 3e-5, "D": 3e-5}
NAME = re.compile(r"rl-(?:(x1|kl)-)?n-s(\d)-(\w+?)-lr([0-9.e-]+)$")


def load(path):
    try:
        return json.loads(Path(path).read_text())
    except Exception:
        return None


def rows(w1):
    out, seen = [], set()
    for item in sorted(Path(w1).glob("p15-w1-part*/rl-*")):
        if not (item / "w1.json").exists() or item.name in seen:
            continue  # an item two parts both measured (a helper part meeting another) counts once: the first folder
        seen.add(item.name)
        m = NAME.match(item.name)
        track = "S" if item.name.startswith("rl-s-") else "N"
        rec = {"run": item.name, "track": track}
        if m:
            kind, seed, arm, lr = m.groups()
            rec.update(set=kind or "n", seed=int(seed), arm=arm, lr=float(lr))
        else:
            arm, lr = re.match(r"rl-s-(\w+?)-lr([0-9.e-]+)$", item.name).groups()
            rec.update(set="s", seed=0, arm=arm, lr=float(lr))
        loss = load(item / "loss.json")
        if loss and loss["meta"]["finished"]:
            pre, post = loss["models"]["pre"]["losses"], loss["models"]["post"]["losses"]
            for k in pre:
                rec[f"pre_{k}"], rec[f"post_{k}"], rec[f"d_{k}"] = pre[k], post[k], post[k] - pre[k]
        pk = load(item / "passk/passk_after.json")
        if pk:
            rec.update({f"after_{k}": v for k, v in pk["overall"].items() if k != "problems"})
            rec["kl_exact"] = (pk.get("kl") or {}).get("kl_exact")
        if track == "N" and rec["set"] in ("n", "kl"):
            arm_file = "stable" if rec["arm"] == "A" else rec["arm"]
            pre_pk = load(ROOT / f"results/stage3/passk-colab/n-s{rec['seed']}-{rec['arm']}/calibration.json") or \
                load(ROOT / f"results/stage3/passk-colab/n-s{rec['seed']}-{arm_file}/calibration.json")
            if pre_pk:
                cells = [c for c in pre_pk["cells"] if c.get("problems")]
                n = sum(c["problems"] for c in cells)
                rec["before_pass64"] = sum(c["pass64"] * c["problems"] for c in cells) / n
        tr = load(item / "trace.json")
        if tr and tr["meta"]["finished"]:
            rec["trace_val_mix"] = tr["hessian_trace"]["post"]["val_mix"]["estimate"]
            rec["entropy_after"] = tr["entropy_ece"]["post"]["mean_entropy"]
        out.append(rec)
    return out


def summarise(rs):
    groups = {}
    for r in rs:
        groups.setdefault((r["set"], r["arm"], r["lr"]), []).append(r)
    table = {}
    for key, g in sorted(groups.items()):
        entry = {"n": len(g), "seeds": sorted(r["seed"] for r in g)}
        for q in ("d_val_fwe", "d_val_mix", "d_tasks", "after_pass1", "after_pass64", "before_pass64", "kl_exact",
                  "trace_val_mix"):
            vals = [r[q] for r in g if r.get(q) is not None]
            if vals:
                entry[q] = {"mean": statistics.fmean(vals), "sd": statistics.stdev(vals) if len(vals) > 1 else None,
                            "n": len(vals)}
        table["|".join(map(str, key))] = entry
    return table


def g2(table):
    arms = {a: table.get(f"n|{a}|{lr}", {}).get("d_val_fwe") for a, lr in PICKS.items()}
    missing = [a for a, v in arms.items() if not v or v["n"] < 3]
    if missing:
        return {"verdict": f"not evaluable yet: arms with < 3 seeds {missing}", "arms": arms}
    small = {a: v["mean"] < 0.02 for a, v in arms.items()}
    pairs = {}
    for i, x in enumerate(PICKS):
        for y in list(PICKS)[i + 1:]:
            bound = 2 * math.sqrt((arms[x]["sd"] ** 2 + arms[y]["sd"] ** 2) / 2)
            pairs[f"{x}-{y}"] = {"diff": arms[x]["mean"] - arms[y]["mean"], "bound": bound,
                                 "within": abs(arms[x]["mean"] - arms[y]["mean"]) <= bound}
    passed = all(small.values()) and all(p["within"] for p in pairs.values())
    return {"verdict": "PASS" if passed else "FAIL", "below_0.02": small, "pairs": pairs, "arms": arms}


def markdown(rs, table, gate):
    lines = ["# W1 — post-hoc measurements of the RL finals (generated by analysis/phase15/g2.py)", "",
             f"Runs measured: {len(rs)}. Δ = after RL − before RL on identical tokens (nats).", "",
             "| set | arm | RL LR | n | Δ val_fwe | Δ val_mix | Δ tasks | pass@64 before → after | pass@1 after | KL(π‖π0) |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]

    def f(e, q, nd=4):
        v = e.get(q)
        if not v:
            return "—"
        return f"{v['mean']:+.{nd}f} ± {v['sd']:.{nd}f}" if v["sd"] is not None else f"{v['mean']:+.{nd}f}"

    for key, e in table.items():
        s, a, lr = key.split("|")
        b, aft = e.get("before_pass64"), e.get("after_pass64")
        pk = f"{b['mean']:.3f} → {aft['mean']:.3f}" if b and aft else (f"→ {aft['mean']:.3f}" if aft else "—")
        lines.append(f"| {s} | {a} | {float(lr):.0e} | {e['n']} | {f(e, 'd_val_fwe')} | {f(e, 'd_val_mix')} | "
                     f"{f(e, 'd_tasks')} | {pk} | {f(e, 'after_pass1', 3)} | {f(e, 'kl_exact', 4)} |")
    lines += ["", f"## G2: {gate['verdict']}", "", "```", json.dumps(gate, indent=1), "```"]
    return "\n".join(lines) + "\n"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--w1", default=str(ROOT / "results/phase15/w1"))
    p.add_argument("--log", action="store_true")
    args = p.parse_args(argv)
    rs = rows(args.w1)
    table = summarise(rs)
    gate = g2(table)
    out = {"time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "runs": rs, "table": table, "G2": gate}
    Path(args.w1).mkdir(parents=True, exist_ok=True)
    (Path(args.w1) / "w1_table.json").write_text(json.dumps(out, indent=1) + "\n")
    (ROOT / "analysis/phase15/W1.md").write_text(markdown(rs, table, gate))
    if args.log and not gate["verdict"].startswith("not evaluable"):
        from analysis.phase15 import decide as D
        D.log("G2", {"w1": str(args.w1), "runs": len(rs)}, {"outcome": gate["verdict"], **gate}, [r["run"] for r in rs])
    print(gate["verdict"], f"({len(rs)} runs)")
    return out


if __name__ == "__main__":
    main()
