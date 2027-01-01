"""Phase 1.6 P1.2 + P1.3 analysis (PREREG P1.2, P1.3): forgetting, move and KL against updates_per_batch k.

    python -m analysis.phase16.offpolicy

Runs (A and B at RL LR 3e-5, seeds 0-2): k = 1 Phase 1 ``rl-n-s<s>-<arm>-lr3e-5`` (W1's measurement), k = 4 W5/A31
``rl-p15-w5-n-s<s>-<arm>-lr3e-5-k4`` (on-run loss.json, or W1c's), k = 2, 8 (and 16 when R11 added it) and the
zeroed-negative k = 4 of P1.2 ``rl-p16-k-...`` (on-run loss.json); KL from W1 (k = 1), P1.3 (k = 4) and P1.2's
measurement (results/phase16/fm). Matched move against SFT (the lowest-LR SFT run of the same arm and seed whose
step-300 ``update_norm`` >= the k-run's, read on its 25-step grid with robust.interp_at). R11 from decide16.
Writes results/phase16/offpolicy/offpolicy.json and analysis/phase16/OFFPOLICY.md.
"""
import json
import math
from pathlib import Path
import statistics

from analysis.phase15 import robust as R
from analysis.phase16 import decide16 as D
from analysis.phase16.predictor import kl_from_passk, loss_delta, read_jsonl, step_norm

ROOT = Path(__file__).resolve().parents[2]
RES15, RES16 = ROOT / "results/phase15", ROOT / "results/phase16"
OUT = RES16 / "offpolicy"
MD = ROOT / "analysis/phase16/OFFPOLICY.md"
SFT_LRS = ("1e-5", "3e-5", "1e-4", "2e-4", "3e-4")
KS = (1, 2, 4, 8, 16)


def name_of(seed, arm, k, negzero=False):
    if k == 1:
        return f"rl-n-s{seed}-{arm}-lr3e-5"
    if k == 4 and not negzero:
        return f"rl-p15-w5-n-s{seed}-{arm}-lr3e-5-k4"
    return f"rl-p16-k-n-s{seed}-{arm}-lr3e-5-k{k}{'-negzero' if negzero else ''}"


def measured(name):
    """(Δ val_fwe on L512, ‖Δθ‖, kl_exact, Δ val_fwe on L32, entropy 251-300, pass1 at 300, source)."""
    w1 = {r["run"]: r for r in json.loads((RES15 / "w1/w1_table.json").read_text())["runs"]}
    dfwe, kl, src = None, None, None
    if name in w1:
        dfwe, kl, src = w1[name]["d_val_fwe"], w1[name].get("kl_exact"), "W1"
    cands = list(RES16.glob(f"fm/*/{name}/loss.json")) + list(RES15.glob(f"w1c/*/{name}/loss.json")) + \
        [RES15 / "w5" / name / "loss.json", RES16 / "k" / name / "loss.json"]
    for f in cands:
        if dfwe is None and f.exists() and loss_delta(f) is not None:
            dfwe, src = loss_delta(f), str(f.relative_to(ROOT))
    for f in RES16.glob(f"fm/*/{name}/passk/passk_after.json"):
        kl = kl_from_passk(f) if kl is None else kl
    d32 = None
    for f in RES16.glob(f"fm/*/{name}/loss32.json"):
        d32 = loss_delta(f)
    host = None  # A42.1: the VM of the final measurement (fm.json)
    for f in RES16.glob(f"fm/*/{name}/fm.json"):
        try:
            host = json.loads(f.read_text()).get("host")
        except (OSError, json.JSONDecodeError):
            pass
    dirs = [d for d in list(ROOT.glob(f"results/stage4/*/{name}")) + list(RES15.glob(f"*/{name}"))
            + list(RES16.glob(f"*/{name}")) if (d / "steps.jsonl").exists()]
    norm = step_norm(dirs)
    ent = p300 = None
    if dirs:
        rows = read_jsonl(dirs[0] / "steps.jsonl")
        w = [r["entropy"] for r in rows if 251 <= r["step"] <= 300]
        ent = statistics.fmean(w) if w else None
        ev = {r["step"]: r["pass1"] for r in read_jsonl(dirs[0] / "eval.jsonl")}
        p300 = ev.get(300)
    return {"run": name, "dfwe": dfwe, "norm": norm, "kl": kl, "dfwe_L32": d32, "entropy_251_300": ent,
            "pass1_300": p300, "source": src, "device": device_of(dirs), "measured_on": host}


def device_of(dirs):
    for d in dirs:
        try:
            c = json.loads((d / "config.json").read_text())["run"]
            return c.get("device")
        except (OSError, KeyError, json.JSONDecodeError):
            continue
    return None


def sft_matched(seed, arm, norm):
    """Δ val_fwe of the same arm and seed's SFT at the k-run's ‖Δθ‖ (lowest LR whose step-300 norm reaches it)."""
    for lr in SFT_LRS:
        rows, src = R.sft_rows(seed, arm, lr)
        if rows is None:
            continue
        if rows[-1]["update_norm"] >= norm:
            return R.interp_at(rows, "update_norm", norm), f"{src} (SFT {lr})"
    return None, "beyond the SFT range"


def sign_p(k, n):
    """One-sided sign test P(X >= k), X ~ Bin(n, 1/2)."""
    return sum(math.comb(n, i) for i in range(k, n + 1)) / 2 ** n


def main():
    table = {}
    for arm in ("A", "B"):
        for seed in (0, 1, 2):
            for k in KS:
                m = measured(name_of(seed, arm, k))
                if m["dfwe"] is not None or m["norm"] is not None:
                    table[(arm, seed, k, False)] = m
            m = measured(name_of(seed, arm, 4, True))
            if m["dfwe"] is not None or m["norm"] is not None:
                table[(arm, seed, 4, True)] = m
    for (arm, seed, k, neg), m in table.items():
        if m["norm"] is not None and k > 1:
            m["sft_at_norm"], m["sft_source"] = sft_matched(seed, arm, m["norm"])
            m["minus_sft"] = None if m["sft_at_norm"] is None or m["dfwe"] is None else m["dfwe"] - m["sft_at_norm"]
        rd = next((d for d in RES16.glob(f"k/{m['run']}") if (d / "segment.json").exists()), None)
        m["r11"] = D.r11(rd) if rd else None
    # rise with k and the sign test
    pairs = []
    for seed in (0, 1, 2):
        for k in (2, 4, 8):
            a1, ak = table.get(("A", seed, 1, False)), table.get(("A", seed, k, False))
            b1, bk = table.get(("B", seed, 1, False)), table.get(("B", seed, k, False))
            if all(x and x["dfwe"] is not None for x in (a1, ak, b1, bk)):
                d = (bk["dfwe"] - b1["dfwe"]) - (ak["dfwe"] - a1["dfwe"])
                pairs.append({"seed": seed, "k": k, "rise_A": ak["dfwe"] - a1["dfwe"], "rise_B": bk["dfwe"] - b1["dfwe"],
                              "B_minus_A": d})
    pos = sum(p["B_minus_A"] > 0 for p in pairs)
    # P1.2b (A42): k = 16 beside the pre-registered 9-pair test, reported with no gate
    pairs16 = []
    for seed in (0, 1, 2):
        a1, ak = table.get(("A", seed, 1, False)), table.get(("A", seed, 16, False))
        b1, bk = table.get(("B", seed, 1, False)), table.get(("B", seed, 16, False))
        if all(x and x["dfwe"] is not None for x in (a1, ak, b1, bk)):
            pairs16.append({"seed": seed, "k": 16, "rise_A": ak["dfwe"] - a1["dfwe"], "rise_B": bk["dfwe"] - b1["dfwe"],
                            "B_minus_A": (bk["dfwe"] - b1["dfwe"]) - (ak["dfwe"] - a1["dfwe"])})
    all12 = pairs + pairs16
    pos12 = sum(p["B_minus_A"] > 0 for p in all12)

    def slope_rows(ks):
        rows = []
        for seed in (0, 1, 2):
            row = {"seed": seed}
            for arm in ("A", "B"):
                pts = [(math.log2(k), math.log(table[(arm, seed, k, False)]["dfwe"])) for k in ks
                       if table.get((arm, seed, k, False)) and (table[(arm, seed, k, False)]["dfwe"] or 0) > 0]
                if len(pts) >= 3:
                    mx, my = statistics.fmean(p[0] for p in pts), statistics.fmean(p[1] for p in pts)
                    row[arm] = sum((x - mx) * (y - my) for x, y in pts) / sum((x - mx) ** 2 for x, _ in pts)
            if "A" in row and "B" in row:
                row["B_minus_A"] = row["B"] - row["A"]
            rows.append(row)
        return rows
    slopes = slope_rows((1, 2, 4, 8))
    slopes16 = slope_rows((1, 2, 4, 8, 16)) if pairs16 else []
    neg = []
    for arm in ("A", "B"):
        for seed in (0, 1, 2):
            p4, z4 = table.get((arm, seed, 4, False)), table.get((arm, seed, 4, True))
            if p4 and z4 and None not in (p4["dfwe"], z4["dfwe"], p4["norm"], z4["norm"]):
                neg.append({"arm": arm, "seed": seed, "dfwe_ratio": z4["dfwe"] / p4["dfwe"],
                            "norm_ratio": z4["norm"] / p4["norm"],
                            "per_move2_ratio": (z4["dfwe"] / z4["norm"] ** 2) / (p4["dfwe"] / p4["norm"] ** 2)})
    mech = {}
    for arm in ("A", "B"):
        rows = [r for r in neg if r["arm"] == arm]
        mech[arm] = {"n": len(rows), "holds": len(rows) == 3 and all(r["per_move2_ratio"] < 0.5 for r in rows)}
    res = {"table": [{"arm": a, "seed": s, "k": k, "negzero": n, **m} for (a, s, k, n), m in sorted(table.items())],
           "rise_pairs": pairs, "sign_test": {"positive": pos, "n": len(pairs), "p_one_sided": sign_p(pos, len(pairs))
                                              if pairs else None},
           "per_k": {k: {"positive": sum(p["B_minus_A"] > 0 for p in pairs if p["k"] == k),
                         "n": sum(p["k"] == k for p in pairs)} for k in (2, 4, 8)},
           "slopes": slopes, "negzero": neg, "mechanism": mech,
           "p12b_k16": {"rise_pairs": pairs16, "positive_k16": sum(p["B_minus_A"] > 0 for p in pairs16), "n_k16": len(pairs16),
                        "sign_test_12": {"positive": pos12, "n": len(all12),
                                         "p_one_sided": sign_p(pos12, len(all12)) if pairs16 else None},
                        "slopes_1_to_16": slopes16}}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "offpolicy.json").write_text(json.dumps(res, indent=1) + "\n")
    MD.write_text(markdown(res))
    print(json.dumps({"rows": len(res["table"]), "pairs": len(pairs), "negzero": len(neg)}))
    return res


def f(x, nd=4):
    return "—" if x is None else f"{x:+.{nd}f}" if nd == 4 else f"{x:.{nd}f}"


def markdown(res):
    L = ["# Phase 1.6 P1.2 / P1.3 — off-policy dose (updates_per_batch k) and the zeroed-negative control", "",
         "Generated by `analysis/phase16/offpolicy.py` from committed logs; do not edit. A and B at RL LR 3e-5.", "",
         "| arm | seed | k | negatives zeroed | Δ val_fwe (L512) | Δ val_fwe (L32) | ‖Δθ‖ | kl_exact | SFT Δ at same ‖Δθ‖ | k-run − SFT | entropy 251–300 | pass@1 300 | R11 | device | measured on | source |",
         "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in res["table"]:
        r11 = r.get("r11")
        L.append(f"| {r['arm']} | {r['seed']} | {r['k']} | {'yes' if r['negzero'] else ''} | {f(r['dfwe'])} | "
                 f"{f(r['dfwe_L32'])} | {f(r['norm'], 2)} | {f(r['kl'])} | {f(r.get('sft_at_norm'))} | "
                 f"{f(r.get('minus_sft'))} | {f(r['entropy_251_300'])} | {f(r['pass1_300'], 3)} | "
                 f"{'—' if r11 is None else ('collapsed' if r11['collapsed'] else 'healthy')} | {r['device'] or '—'} | "
                 f"{r.get('measured_on') or '—'} | {r['source'] or '—'} |")
    st = res["sign_test"]
    L += ["", "## B's rise with k against A's (rise = Δ(k) − Δ(k = 1))", "",
          "| seed | k | rise A | rise B | B − A |", "| --- | --- | --- | --- | --- |"]
    for p in res["rise_pairs"]:
        L.append(f"| {p['seed']} | {p['k']} | {f(p['rise_A'])} | {f(p['rise_B'])} | {f(p['B_minus_A'])} |")
    pv = "—" if st["p_one_sided"] is None else f"{st['p_one_sided']:.3f}"
    L += ["", f"Sign test (one-sided, B − A > 0): {st['positive']}/{st['n']} pairs, p = {pv}; per k: "
          + ", ".join(f"k = {k}: {v['positive']}/{v['n']}" for k, v in res["per_k"].items()), "",
          "| seed | slope of log Δ on log₂ k, A | B | B − A |", "| --- | --- | --- | --- |"]
    for s in res["slopes"]:
        L.append(f"| {s['seed']} | {f(s.get('A'), 3)} | {f(s.get('B'), 3)} | {f(s.get('B_minus_A'), 3)} |")
    b16 = res["p12b_k16"]
    if b16["rise_pairs"]:
        t12 = b16["sign_test_12"]
        L += ["", "### P1.2b — k = 16 (A42: beside the pre-registered k ∈ {2, 4, 8} test above, reported, no gate)", "",
              "| seed | k | rise A | rise B | B − A |", "| --- | --- | --- | --- | --- |"]
        for p in b16["rise_pairs"]:
            L.append(f"| {p['seed']} | 16 | {f(p['rise_A'])} | {f(p['rise_B'])} | {f(p['B_minus_A'])} |")
        L += ["", f"k = 16: {b16['positive_k16']}/{b16['n_k16']}; sign test over the {t12['n']} pairs with k = 16 (one-sided, "
              f"B − A > 0): {t12['positive']}/{t12['n']}, p = {t12['p_one_sided']:.3f}", "",
              "| seed | slope of log Δ on log₂ k, k ∈ {1, 2, 4, 8, 16}, A | B | B − A |", "| --- | --- | --- | --- |"]
        for s in b16["slopes_1_to_16"]:
            L.append(f"| {s['seed']} | {f(s.get('A'), 3)} | {f(s.get('B'), 3)} | {f(s.get('B_minus_A'), 3)} |")
    L += ["", "## Zeroed negative advantages (k = 4) against plain k = 4", "",
          "| arm | seed | Δ ratio | ‖Δθ‖ ratio | Δ/‖Δθ‖² ratio |", "| --- | --- | --- | --- | --- |"]
    for r in res["negzero"]:
        L.append(f"| {r['arm']} | {r['seed']} | {r['dfwe_ratio']:.3f} | {r['norm_ratio']:.3f} | {r['per_move2_ratio']:.3f} |")
    L += ["", "Mechanism prediction (PREREG: holds for an arm iff Δ/‖Δθ‖² of negzero ÷ plain k = 4 < 0.5 on all 3 seeds): "
          + "; ".join(f"{a}: " + (("holds" if v["holds"] else "does not hold") if v["n"] == 3 else
                                   f"pending (n = {v['n']} of 3)") + (f" (n = {v['n']})" if v["n"] == 3 else "")
                      for a, v in res["mechanism"].items())]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
