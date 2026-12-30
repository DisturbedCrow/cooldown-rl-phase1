"""Phase 1.5 robustness checks of the forgetting claims (PREREG A28, A29; exploratory, no gate).

    python -m analysis.phase15.robust [--log]

SFT (W2 seeds 0-2 at 3e-5 and 1e-4; w2x seeds 0-2 at 2e-4 and 3e-4; w2y seeds 3-5 at 3e-5, 1e-4, 3e-4), B vs C,
paired by seed, per LR:
  * matched update norm (A29.1, primary): ||dtheta||* = min of the two arms' step-300 update_norm; each arm's
    Delta val_fwe linear in update_norm on its 25-step eval grid (first crossing), read at ||dtheta||*;
  * matched steps (300) (A28.1's reading), G3's matched accuracy (a* = min of the step-300 pass1; first crossing),
    Delta val_fwe / ||dtheta||^2 at 300, absolute val_fwe at 300;
  * flag "LR too high" when an arm's step-300 pass1 is not above its step 0 by > 0.02 (A18's clause).
  Test: paired one-sided t (H1: B - C > 0), df n - 1; Holm over {3e-5, 1e-4, 3e-4} for the primary statistic; the
  2-sd rule beside it; a one-sided sign test over every seed x LR pair.
RL (W1 seeds 0-2, W1b seeds 3-5; A29.2): B - C Delta val_fwe at B's step-300 update_norm, C's Delta val_fwe linear in
update_norm between its 1e-5 and 3e-5 finals (extrapolated linearly when B's norm is outside them, flagged); and at
matched LR (A28.2). Also B@1e-4 (Colab post-measure) vs C@1e-4 (W1c) when present.
Writes results/phase15/robust/robust.json and analysis/phase15/ROBUST.md.
"""
import argparse
import json
import math
from pathlib import Path
import re
import statistics

from analysis.phase15 import decide as D
from analysis.phase15.mediation import t_two_sided_p

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results/phase15"
SFT_DIRS = {"w2": "p15-w2-n-s{s}-{a}-lr{lr}", "w2x": "p15-w2x-n-s{s}-{a}-lr{lr}", "w2y": "p15-w2y-n-s{s}-{a}-lr{lr}"}
SFT_LRS = ("3e-5", "1e-4", "2e-4", "3e-4")
HOLM_LRS = ("3e-5", "1e-4", "3e-4")
W2_LR_NAME = {"3e-5": "3e-05", "1e-4": "0.0001"}


def pv(p):
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


def sft_rows(seed, arm, lr):
    """eval.jsonl rows of a finished 300-step SFT run, from whichever wave holds it (None if absent)."""
    names = [f"p15-w2-n-s{seed}-{arm}-lr{lr}", f"p15-w2x-n-s{seed}-{arm}-lr{lr}", f"p15-w2y-n-s{seed}-{arm}-lr{lr}"]
    if lr in W2_LR_NAME:
        names.append(f"p15-w2-n-s{seed}-{arm}-lr{W2_LR_NAME[lr]}")
    for wave in ("w2", "w2x", "w2y"):
        for n in names:
            d = RES / wave / n
            ev = d / "run/eval.jsonl"
            if ev.exists() and (d / "DONE").exists() and (d / "DONE").read_text().strip() == "0":
                rows = D.read_jsonl(ev)
                if rows and rows[-1]["step"] == 300:
                    return rows, f"{wave}/{n}"
    return None, None


def interp_at(rows, key, target, value="loss_val_fwe"):
    """Delta `value` where `key` first reaches `target` (linear between eval points); 0 if key(0) >= target."""
    base = rows[0][value]
    if rows[0][key] >= target:
        return 0.0
    for a, b in zip(rows, rows[1:]):
        if b[key] >= target:
            f = (target - a[key]) / (b[key] - a[key]) if b[key] != a[key] else 1.0
            return a[value] + f * (b[value] - a[value]) - base
    return None


def paired(diffs):
    xs = [d for d in diffs if d is not None]
    n = len(xs)
    if n < 2:
        return {"n": n, "diffs": xs}
    m, sd = statistics.mean(xs), statistics.stdev(xs)
    se = sd / math.sqrt(n)
    t = m / se if se > 0 else math.inf
    p2 = t_two_sided_p(t, n - 1) if math.isfinite(t) else 0.0
    p1 = p2 / 2 if t > 0 else 1 - p2 / 2
    half = D.tq(D.T975, n - 1) * se
    return {"n": n, "diffs": xs, "mean": m, "sd": sd, "t": t, "p_one_sided": p1, "ci95": [m - half, m + half],
            "positive": sum(x > 0 for x in xs), "exceeds_2sd": m > 2 * sd}


def holm(ps):
    """Holm-adjusted p-values for a dict name -> p."""
    order = sorted(ps, key=ps.get)
    out, run = {}, 0.0
    for i, k in enumerate(order):
        run = max(run, min(1.0, (len(order) - i) * ps[k]))
        out[k] = run
    return out


def binom_tail(k, n):
    """P(X >= k), X ~ Bin(n, 1/2)."""
    return sum(math.comb(n, j) for j in range(k, n + 1)) / 2 ** n


def sft():
    out = {}
    for lr in SFT_LRS:
        per = []
        for s in range(6):
            b, sb = sft_rows(s, "B", lr)
            c, sc = sft_rows(s, "C", lr)
            if b is None or c is None:
                continue
            nb, nc = b[-1]["update_norm"], c[-1]["update_norm"]
            star = min(nb, nc)
            a_star = min(b[-1]["pass1"], c[-1]["pass1"])
            fb, fc = b[-1]["loss_val_fwe"] - b[0]["loss_val_fwe"], c[-1]["loss_val_fwe"] - c[0]["loss_val_fwe"]
            row = {"seed": s, "sources": [sb, sc], "norm_B": nb, "norm_C": nc, "norm_star": star,
                   "matched_norm": _sub(interp_at(b, "update_norm", star), interp_at(c, "update_norm", star)),
                   "matched_steps": fb - fc, "a_star": a_star,
                   "matched_acc": _sub(interp_at(b, "pass1", a_star), interp_at(c, "pass1", a_star)),
                   "per_norm2_B": fb / nb ** 2, "per_norm2_C": fc / nc ** 2,
                   "val_fwe_300_B": b[-1]["loss_val_fwe"], "val_fwe_300_C": c[-1]["loss_val_fwe"],
                   "val_fwe_0_B": b[0]["loss_val_fwe"], "val_fwe_0_C": c[0]["loss_val_fwe"],
                   "pass1_B": [b[0]["pass1"], b[-1]["pass1"]], "pass1_C": [c[0]["pass1"], c[-1]["pass1"]],
                   "lr_too_high": [a for a, r in (("B", b), ("C", c)) if r[-1]["pass1"] - r[0]["pass1"] <= 0.02]}
            per.append(row)
        out[lr] = {"per_seed": per, **{k: paired([r[k] for r in per]) for k in ("matched_norm", "matched_steps", "matched_acc")},
                   "ratio_per_norm2": paired([r["per_norm2_B"] / r["per_norm2_C"] - 1 for r in per if r["per_norm2_C"] > 0]),
                   "seeds_0_2": paired([r["matched_norm"] for r in per if r["seed"] <= 2]),
                   "seeds_3_5": paired([r["matched_norm"] for r in per if r["seed"] >= 3])}
    ps = {lr: out[lr]["matched_norm"]["p_one_sided"] for lr in HOLM_LRS if "p_one_sided" in out[lr]["matched_norm"]}
    adj = holm(ps)
    for lr, p in adj.items():
        out[lr]["matched_norm"]["p_holm"] = p
        out[lr]["reading"] = ("B forgets more than C per unit move" if p < 0.05 else "no difference shown") + \
            f" (n = {out[lr]['matched_norm']['n']})"
    for lr in HOLM_LRS:  # A28.1's reading (matched steps, 95% CI above 0 on 6 seeds)
        ms = out[lr]["matched_steps"]
        out[lr]["reading_a28"] = (("B forgets more than C at matched steps" if ms["ci95"][0] > 0 else "no difference shown")
                                  + f" (n = {ms['n']})") if ms.get("n", 0) >= 2 else "—"
    hits = [lr for lr in HOLM_LRS if out[lr]["reading_a28"].startswith("B forgets more") and out[lr]["matched_steps"]["n"] == 6]
    out["a28_statement"] = ("The published direction (cooldown → more forgetting) appears at larger SFT moves at 81M; G3's "
                            "NO-GO rests on the R8-picked LR and on G3's matched-accuracy read (A28.1's fixed text)."
                            if hits and "3e-5" not in hits else None)
    out["a28_hits"] = hits
    allp = [r["matched_norm"] for lr in SFT_LRS for r in out[lr]["per_seed"] if r["matched_norm"] is not None]
    out["sign_test_all_pairs"] = {"positive": sum(x > 0 for x in allp), "n": len(allp),
                                  "p_one_sided": binom_tail(sum(x > 0 for x in allp), len(allp)) if allp else None}
    return out


def _sub(a, b):
    return None if a is None or b is None else a - b


def rl_runs():
    """name -> (d_val_fwe, step-300 update_norm) for Track N RL finals measured by W1 / W1b / W1c."""
    meas = {}
    t = RES / "w1/w1_table.json"
    if t.exists():
        for r in json.loads(t.read_text())["runs"]:
            if r.get("d_val_fwe") is not None:
                meas[r["run"]] = r["d_val_fwe"]
    for f in list((RES / "w1b").glob("*/*/loss.json")) + list((RES / "w1c").glob("*/*/loss.json")):
        d = json.loads(f.read_text())
        dv = _loss_delta(d, "val_fwe")
        if dv is not None:
            meas[f.parent.name] = dv
    for f in RES.glob("w3a/rl-p15-w3a-n-s*-B-lr1e-4/loss.json"):  # Colab post_measure (A29.3)
        dv = _loss_delta(json.loads(f.read_text()), "val_fwe")
        if dv is not None:
            meas[f.parent.name] = dv
    return meas


def _loss_delta(d, key):
    """post - pre of an analysis.measure loss.json (models 'pre' and 'post')."""
    try:
        return d["models"]["post"]["losses"][key] - d["models"]["pre"]["losses"][key]
    except (KeyError, TypeError):
        return None


def rl_norm(name):
    for f in list(ROOT.glob(f"results/stage4/*/{name}/steps.jsonl")) + list(RES.glob(f"*/{name}/steps.jsonl")):
        rows = [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
        at = [r for r in rows if r.get("step") == 300 and "update_norm" in r]
        if at:
            return at[-1]["update_norm"]
    return None


def rl_gained(name):
    """False when the run's step-300 pass1 is not above its step 0 by > 0.02 (unstable or no learning; A18's clause)."""
    for f in list(ROOT.glob(f"results/stage4/*/{name}/eval.jsonl")) + list(RES.glob(f"*/{name}/eval.jsonl")):
        ev = {r["step"]: r["pass1"] for r in D.read_jsonl(f)}
        if 0 in ev and 300 in ev:
            return ev[300] - ev[0] > 0.02
    return True


def rl_name(seed, arm, lr):
    lrs = {3e-5: "3e-5", 1e-5: "1e-5", 1e-4: "1e-4"}[lr]
    if seed <= 2:
        return f"rl-n-s{seed}-{arm}-lr{lrs}" if lr != 1e-4 else f"rl-p15-w3a-n-s{seed}-{arm}-lr1e-4"
    return f"rl-p15-w6-n-s{seed}-{arm}-lr{lrs}"


def rl():
    meas = rl_runs()
    out = {"matched_lr": {}, "matched_norm_3e-5": None}
    for lr in (3e-5, 1e-5, 1e-4):
        diffs, per = [], []
        for s in range(6):
            b, c = meas.get(rl_name(s, "B", lr)), meas.get(rl_name(s, "C", lr))
            if b is None or c is None:
                continue
            flags = [a for a in ("B", "C") if not rl_gained(rl_name(s, a, lr))]
            per.append({"seed": s, "B": b, "C": c, "no_rl_gain": flags})
            diffs.append(b - c)
        out["matched_lr"][f"{lr:.0e}"] = {"per_seed": per, **paired(diffs)}
    per = []
    for s in range(6):
        nb, fb = rl_norm(rl_name(s, "B", 3e-5)), meas.get(rl_name(s, "B", 3e-5))
        pts = [(rl_norm(rl_name(s, "C", lr)), meas.get(rl_name(s, "C", lr))) for lr in (1e-5, 3e-5)]
        if nb is None or fb is None or any(x is None or y is None for x, y in pts):
            continue
        (n1, f1), (n3, f3) = pts
        fc = f1 + (nb - n1) / (n3 - n1) * (f3 - f1) if n3 != n1 else None
        per.append({"seed": s, "norm_B": nb, "dfwe_B": fb, "C_points": pts, "dfwe_C_at_norm_B": fc,
                    "extrapolated": not (min(n1, n3) <= nb <= max(n1, n3)), "diff": None if fc is None else fb - fc})
    out["matched_norm_3e-5"] = {"per_seed": per, **paired([p["diff"] for p in per])}
    out["w5_matched_lr"] = w5_matched_lr()
    return out


def w5_matched_lr():
    """A31: k = 1 -> k = 4 rise in Delta val_fwe of A and B, both at RL LR 3e-5 (W5's A runs; A31's B runs; k = 1 =
    Phase 1's sweep finals with W1's loss.json). B's k = 4 loss: the run's on-lane loss.json, else W1c's."""
    from analysis.phase15.w5 import d_val_fwe, pass1_300
    R = ROOT / "results"
    per = []
    for s_ in (0, 1, 2):
        row = {"seed": s_}
        for arm in ("A", "B"):
            k1run = R / f"stage4/sweep/rl-n-s{s_}-{arm}-lr3e-5"
            k1loss = sorted(R.glob(f"phase15/w1/p15-w1-part*/rl-n-s{s_}-{arm}-lr3e-5/loss.json"))
            k4run = R / f"phase15/w5/rl-p15-w5-n-s{s_}-{arm}-lr3e-5-k4"
            k4loss = [f for f in [k4run / "loss.json"] if f.exists() and d_val_fwe(f) is not None] or \
                sorted(R.glob(f"phase15/w1c/*/rl-p15-w5-n-s{s_}-{arm}-lr3e-5-k4/loss.json"))  # an unfinished on-run file: W1c's
            row[arm] = {"k1": d_val_fwe(k1loss[0]) if k1loss else None, "k4": d_val_fwe(k4loss[0]) if k4loss else None,
                        "pass1_k1": pass1_300(k1run) if k1run.exists() else None,
                        "pass1_k4": pass1_300(k4run) if k4run.exists() else None}
            r = row[arm]
            r["rise"] = None if r["k1"] is None or r["k4"] is None else r["k4"] - r["k1"]
        row["B_rise_minus_A_rise"] = (None if row["A"]["rise"] is None or row["B"]["rise"] is None
                                      else row["B"]["rise"] - row["A"]["rise"])
        per.append(row)
    d = [r["B_rise_minus_A_rise"] for r in per]
    complete = all(x is not None for x in d)
    reading = (("the thesis' prediction holds at matched LR" if all(x > 0 for x in d) else
                "the thesis' prediction does not hold at matched LR") if complete else "incomplete")
    return {"per_seed": per, "reading": reading, **paired(d)}


def track_s_sft():
    """A32.1: Track S (SmolLM2-135M, one pretraining seed) B_S vs C_S at matched update norm, paired by SFT seed."""
    out = {}
    for lr in ("1e-5", "3e-5", "1e-4"):
        per = []
        for k in (0, 1, 2):
            suf = f"-sftseed{k}" if k else ""
            rows = {}
            for arm in ("B", "C"):
                d = RES / "w7" / f"p15-w7-s-{arm}-lr{lr}{suf}"
                ev = d / "run/eval.jsonl"
                if ev.exists() and (d / "DONE").exists() and (d / "DONE").read_text().strip() == "0":
                    r = D.read_jsonl(ev)
                    if r and r[-1]["step"] == 300:
                        rows[arm] = r
            if len(rows) < 2:
                continue
            b, c = rows["B"], rows["C"]
            star = min(b[-1]["update_norm"], c[-1]["update_norm"])
            row = {"sft_seed": k, "norm_B": b[-1]["update_norm"], "norm_C": c[-1]["update_norm"]}
            for key in ("loss_val_fwe", "loss_val_mix"):
                row[key] = _sub(interp_at(b, "update_norm", star, key), interp_at(c, "update_norm", star, key))
            row["pass1_B"], row["pass1_C"] = [b[0]["pass1"], b[-1]["pass1"]], [c[0]["pass1"], c[-1]["pass1"]]
            per.append(row)
        out[lr] = {"per_seed": per, "fwe": paired([r["loss_val_fwe"] for r in per]), "mix": paired([r["loss_val_mix"] for r in per])}
    ps = {lr: v["fwe"]["p_one_sided"] for lr, v in out.items() if "p_one_sided" in v["fwe"]}
    for lr, pp in holm(ps).items():
        out[lr]["fwe"]["p_holm"] = pp
        n = out[lr]["fwe"]["n"]
        out[lr]["reading"] = ("B_S forgets more than C_S per unit move" if pp < 0.05 else "no difference shown") + f" (n = {n} SFT seeds)"
    return out


def rl_matched_direct():
    """A32.2: B@3e-5 vs C@2.6e-5 (C's LR chosen so its update norm matches B's), Delta val_fwe on 6 seeds."""
    meas = rl_runs()
    per = []
    for s_ in range(6):
        cname = f"rl-p15-w6m-n-s{s_}-C-lr2.6e-5"
        f = RES / "w6m" / cname / "loss.json"
        fc = _loss_delta(json.loads(f.read_text()), "val_fwe") if f.exists() else None
        fb = meas.get(rl_name(s_, "B", 3e-5))
        if fc is None or fb is None:
            continue
        per.append({"seed": s_, "dfwe_B": fb, "dfwe_C": fc, "norm_B": rl_norm(rl_name(s_, "B", 3e-5)), "norm_C": rl_norm(cname),
                    "diff": fb - fc, "C_no_rl_gain": not rl_gained(cname)})
    st = paired([p["diff"] for p in per])
    st["reading"] = (("B forgets more than C at a matched RL move" if st.get("p_one_sided", 1) < 0.05 else "no difference shown")
                     + f" (n = {st.get('n', 0)})") if st.get("n", 0) >= 2 else "—"
    return {"per_seed": per, **st}


def _w6m_delta(name):
    f = RES / "w6m" / name / "loss.json"
    return _loss_delta(json.loads(f.read_text()), "val_fwe") if f.exists() else None


def _reading(st, what):
    if st.get("n", 0) < 2:
        return "—"
    return (what if st.get("p_one_sided", 1) < 0.05 else "no difference shown") + f" (n = {st['n']})"


def rl_small_move():
    """A33.1: B@1e-5 vs C@7e-6 (C's LR chosen so its update norm matches B@1e-5's), Delta val_fwe on 6 seeds (primary);
    beside it B - C at B's step-300 norm with C linear in norm between its 7e-6 and 1e-5 finals."""
    meas = rl_runs()
    per = []
    for s_ in range(6):
        cname = f"rl-p15-w6m-n-s{s_}-C-lr7e-6"
        fc, fb = _w6m_delta(cname), meas.get(rl_name(s_, "B", 1e-5))
        if fc is None or fb is None:
            continue
        nb, nc = rl_norm(rl_name(s_, "B", 1e-5)), rl_norm(cname)
        n1, f1 = rl_norm(rl_name(s_, "C", 1e-5)), meas.get(rl_name(s_, "C", 1e-5))
        fci = None if None in (nb, nc, n1, f1) or n1 == nc else fc + (nb - nc) / (n1 - nc) * (f1 - fc)
        per.append({"seed": s_, "dfwe_B": fb, "dfwe_C": fc, "norm_B": nb, "norm_C": nc, "diff": fb - fc,
                    "C_no_rl_gain": not rl_gained(cname), "dfwe_C_at_norm_B": fci,
                    "diff_interp": None if fci is None else fb - fci,
                    "extrapolated": None if None in (nb, nc, n1) else not (min(nc, n1) <= nb <= max(nc, n1))})
    st = paired([p["diff"] for p in per])
    st["reading"] = _reading(st, "B forgets more than C at a matched small RL move")
    st["interp"] = paired([p["diff_interp"] for p in per if p["diff_interp"] is not None])
    return {"per_seed": per, **st}


def rl_matched_norm_1e4():
    """A33.2: B@1e-4 - C at B's step-300 norm, C linear in norm between its 3e-5 and 1e-4 finals; seeds where an arm
    gained no RL accuracy (A18's clause) flagged, and the statistic also without them."""
    meas = rl_runs()
    per = []
    for s_ in range(6):
        bn = rl_name(s_, "B", 1e-4)
        nb, fb = rl_norm(bn), meas.get(bn)
        pts = [(rl_norm(rl_name(s_, "C", lr)), meas.get(rl_name(s_, "C", lr))) for lr in (3e-5, 1e-4)]
        if nb is None or fb is None or any(x is None or y is None for x, y in pts):
            continue
        (n3, f3), (n4, f4) = pts
        fc = f3 + (nb - n3) / (n4 - n3) * (f4 - f3) if n4 != n3 else None
        flags = [a for a in ("B", "C") if not rl_gained(rl_name(s_, a, 1e-4))]
        per.append({"seed": s_, "norm_B": nb, "dfwe_B": fb, "C_points": pts, "dfwe_C_at_norm_B": fc,
                    "extrapolated": not (min(n3, n4) <= nb <= max(n3, n4)), "diff": None if fc is None else fb - fc,
                    "no_rl_gain": flags})
    st = paired([p["diff"] for p in per if p["diff"] is not None])
    st["without_no_gain_seeds"] = paired([p["diff"] for p in per if p["diff"] is not None and not p["no_rl_gain"]])
    return {"per_seed": per, **st}


def sft_seed_spread():
    """A32.5: Track N, 1e-4: the matched-norm B - C with SFT seed 1 against SFT seed 0, per pretraining seed 0-2."""
    per = []
    for s_ in (0, 1, 2):
        vals = {}
        for k, suf in ((0, ""), (1, "-sftseed1")):
            rows = {}
            for arm in ("B", "C"):
                for wave in ("w2", "w2x"):
                    for lrname in ("1e-4", "0.0001"):
                        d = RES / wave / f"p15-{wave}-n-s{s_}-{arm}-lr{lrname}{suf}"
                        ev = d / "run/eval.jsonl"
                        if ev.exists() and (d / "DONE").exists():
                            r = D.read_jsonl(ev)
                            if r and r[-1]["step"] == 300:
                                rows[arm] = r
            if len(rows) == 2:
                b, c = rows["B"], rows["C"]
                star = min(b[-1]["update_norm"], c[-1]["update_norm"])
                vals[k] = _sub(interp_at(b, "update_norm", star), interp_at(c, "update_norm", star))
        if 0 in vals and 1 in vals:
            per.append({"seed": s_, "sft_seed0": vals[0], "sft_seed1": vals[1], "abs_diff": abs(vals[1] - vals[0])})
    return {"per_seed": per, "mean_abs_sft_seed_diff": statistics.mean([p["abs_diff"] for p in per]) if per else None}


def fmt(x, nd=4, sign=True):
    return "—" if x is None else (f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}")


def stat_cell(st):
    if st.get("n", 0) < 2:
        return f"n = {st.get('n', 0)}"
    extra = f", Holm p {pv(st['p_holm'])}" if "p_holm" in st else ""
    return (f"{fmt(st['mean'])} ± {st['sd']:.4f} (n {st['n']}, {st['positive']}/{st['n']} > 0, one-sided p "
            f"{pv(st['p_one_sided'])}{extra}; 95% CI [{fmt(st['ci95'][0])}, {fmt(st['ci95'][1])}]; 2-sd rule "
            f"{'met' if st['exceeds_2sd'] else 'not met'})")


def markdown(s, r):
    L = ["# Robustness of the forgetting claims (PREREG A28, A29; exploratory)", "",
         "Generated by `analysis/phase15/robust.py` (`results/phase15/robust/robust.json`); do not edit. B − C Δ val_fwe "
         "(nats; > 0 = the cooled-down model forgets more), paired by pretraining seed. Not a gate: G3 stays as logged.", "",
         "## SFT: B − C forgetting per LR", "",
         "| SFT LR | matched update norm (A29.1, primary) | matched steps (A28.1) | G3's matched accuracy | reading A29 | reading A28 |",
         "| --- | --- | --- | --- | --- | --- |"]
    for lr in SFT_LRS:
        x = s[lr]
        L.append(f"| {lr} | {stat_cell(x['matched_norm'])} | {stat_cell(x['matched_steps'])} | "
                 f"{stat_cell(x['matched_acc'])} | {x.get('reading', 'not in the Holm family (seeds 0–2 only)' if lr == '2e-4' else '—')} | "
                 f"{x.get('reading_a28', '—')} |")
    if s.get("a28_statement"):
        L += ["", f"**A28.1:** {s['a28_statement']}"]
    st = s["sign_test_all_pairs"]
    L += ["", f"Sign test over every seed × LR pair (matched update norm): {st['positive']}/{st['n']} positive, "
          f"one-sided p = {st['p_one_sided']:.4f}." if st["n"] else "", "",
          "**Per seed** (matched update norm; norms at step 300; B's and C's absolute val_fwe at step 0 → 300; LR-too-high flags):", "",
          "| LR | seed | ‖Δθ‖ B / C | B − C at matched norm | at 300 steps | at matched acc. | val_fwe B (0 → 300) | val_fwe C (0 → 300) | pass1 B (0 → 300) | pass1 C (0 → 300) | flags |",
          "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for lr in SFT_LRS:
        for p in s[lr]["per_seed"]:
            L.append(f"| {lr} | {p['seed']} | {p['norm_B']:.2f} / {p['norm_C']:.2f} | {fmt(p['matched_norm'])} | "
                     f"{fmt(p['matched_steps'])} | {fmt(p['matched_acc'])} | {p['val_fwe_0_B']:.3f} → {p['val_fwe_300_B']:.3f} | "
                     f"{p['val_fwe_0_C']:.3f} → {p['val_fwe_300_C']:.3f} | {p['pass1_B'][0]:.3f} → {p['pass1_B'][1]:.3f} | "
                     f"{p['pass1_C'][0]:.3f} → {p['pass1_C'][1]:.3f} | {', '.join(p['lr_too_high']) + ' LR too high' if p['lr_too_high'] else ''} |")
    L += ["", "Forgetting per unit squared move (Δ val_fwe / ‖Δθ‖² at 300), B relative to C (B/C − 1):", ""]
    for lr in SFT_LRS:
        L.append(f"- {lr}: {stat_cell(s[lr]['ratio_per_norm2'])}")
    L += ["", "Seeds 0–2 vs seeds 3–5 (matched update norm):", ""]
    for lr in SFT_LRS:
        L.append(f"- {lr}: seeds 0–2 {stat_cell(s[lr]['seeds_0_2'])}; seeds 3–5 {stat_cell(s[lr]['seeds_3_5'])}")
    ts = s.get("track_s") or {}
    if any(v["per_seed"] for v in ts.values()):
        L += ["", "## Second model family: Track S (SmolLM2-135M at its real batch; A32.1)", "",
              "B_S − C_S at matched update norm, paired by SFT seed (one pretraining seed, so this is within-model variation).", "",
              "| SFT LR | Δ val_fwe (FineWeb-Edu shard) | Δ val_mix | reading |", "| --- | --- | --- | --- |"]
        for lr, v in ts.items():
            L.append(f"| {lr} | {stat_cell(v['fwe'])} | {stat_cell(v['mix'])} | {v.get('reading', '—')} |")
    sp = s.get("sft_seed_spread") or {}
    if sp.get("per_seed"):
        L += ["", "**SFT-seed spread on Track N (A32.5, 1e-4):** matched-norm B − C with SFT seed 0 → seed 1: "
              + "; ".join(f"pretraining seed {x['seed']}: {fmt(x['sft_seed0'])} → {fmt(x['sft_seed1'])}" for x in sp["per_seed"])
              + f" (mean |difference| {sp['mean_abs_sft_seed_diff']:.4f}; the pretraining-seed sd at 1e-4 is in the SFT table above)."]
    L += ["", "## RL: B − C forgetting (W1's measurement of the step-300 finals)", "",
          "| comparison | B − C Δ val_fwe |", "| --- | --- |"]
    for lr, x in r["matched_lr"].items():
        fl = [f"seed {p['seed']} {'/'.join(p['no_rl_gain'])}" for p in x["per_seed"] if p["no_rl_gain"]]
        L.append(f"| matched RL LR {lr} | {stat_cell(x)}" + (f"; no RL gain: {', '.join(fl)}" if fl else "") + " |")
    L.append(f"| matched update norm at RL LR 3e-5 (C interpolated between its 1e-5 and 3e-5 finals) | {stat_cell(r['matched_norm_3e-5'])} |")
    md = r.get("matched_direct") or {}
    if md.get("per_seed"):
        L += ["", "## RL at a directly matched move (A32.2): B @ 3e-5 vs C @ 2.6e-5", "",
              f"B − C Δ val_fwe: {stat_cell(md) if md.get('n', 0) >= 2 else 'n < 2'}. Reading: {md.get('reading')}.", "",
              "| seed | ‖Δθ‖ B / C | Δ val_fwe B | Δ val_fwe C | B − C | C gained no RL accuracy |", "| --- | --- | --- | --- | --- | --- |"]
        for x in md["per_seed"]:
            nb, nc = x["norm_B"], x["norm_C"]
            L.append(f"| {x['seed']} | {nb:.2f} / {nc:.2f} | {fmt(x['dfwe_B'])} | {fmt(x['dfwe_C'])} | {fmt(x['diff'])} | {'yes' if x['C_no_rl_gain'] else ''} |")
    sm = r.get("small_move") or {}
    if sm.get("per_seed"):
        L += ["", "## RL at a matched small move (A33.1): B @ 1e-5 vs C @ 7e-6", "",
              f"B − C Δ val_fwe (primary): {stat_cell(sm) if sm.get('n', 0) >= 2 else 'n < 2'}. Reading: {sm.get('reading')}.",
              f"Beside it, C linear in norm between its 7e-6 and 1e-5 finals, read at B's norm: "
              f"{stat_cell(sm['interp']) if sm['interp'].get('n', 0) >= 2 else 'n < 2'}.", "",
              "| seed | ‖Δθ‖ B / C | Δ val_fwe B | Δ val_fwe C | B − C | B − C (C at B's norm) | C gained no RL accuracy |",
              "| --- | --- | --- | --- | --- | --- | --- |"]
        for x in sm["per_seed"]:
            nb, nc = x["norm_B"], x["norm_C"]
            nbs = "—" if nb is None or nc is None else f"{nb:.2f} / {nc:.2f}"
            L.append(f"| {x['seed']} | {nbs} | {fmt(x['dfwe_B'])} | {fmt(x['dfwe_C'])} | {fmt(x['diff'])} | "
                     f"{fmt(x['diff_interp'])}{' (extrapolated)' if x['extrapolated'] else ''} | {'yes' if x['C_no_rl_gain'] else ''} |")
    m4 = r.get("matched_norm_1e-4") or {}
    if m4.get("per_seed"):
        wo = m4["without_no_gain_seeds"]
        L += ["", "## RL at a large move (A33.2): B @ 1e-4 vs C at B's norm (C between its 3e-5 and 1e-4 finals)", "",
              f"B − C Δ val_fwe at B's norm: {stat_cell(m4) if m4.get('n', 0) >= 2 else 'n < 2'}; without seeds where an arm "
              f"gained no RL accuracy: {stat_cell(wo) if wo.get('n', 0) >= 2 else 'n < 2'}.", "",
              "| seed | ‖Δθ‖ B | C's norms (3e-5, 1e-4) | Δ val_fwe B | Δ val_fwe C at B's norm | B − C | no RL gain |",
              "| --- | --- | --- | --- | --- | --- | --- |"]
        for x in m4["per_seed"]:
            (n3, _), (n4, _) = x["C_points"]
            L.append(f"| {x['seed']} | {x['norm_B']:.2f} | {n3:.2f}, {n4:.2f} | {fmt(x['dfwe_B'])} | {fmt(x['dfwe_C_at_norm_B'])}"
                     f"{' (extrapolated)' if x['extrapolated'] else ''} | {fmt(x['diff'])} | {'/'.join(x['no_rl_gain'])} |")
    w5 = r.get("w5_matched_lr")
    if w5:
        L += ["", "## W5 at matched RL LR (A31): k = 1 → k = 4 rise in Δ val_fwe, A and B both at RL LR 3e-5", "",
              "| seed | A k1 → k4 | B k1 → k4 | B's rise − A's rise | pass@1 A k1 → k4 | pass@1 B k1 → k4 |",
              "| --- | --- | --- | --- | --- | --- |"]
        for x in w5["per_seed"]:
            a, b = x["A"], x["B"]
            pf = lambda v: "—" if v is None else f"{v:.3f}"
            L.append(f"| {x['seed']} | {fmt(a['k1'])} → {fmt(a['k4'])} | {fmt(b['k1'])} → {fmt(b['k4'])} | "
                     f"{fmt(x['B_rise_minus_A_rise'])} | {pf(a['pass1_k1'])} → {pf(a['pass1_k4'])} | "
                     f"{pf(b['pass1_k1'])} → {pf(b['pass1_k4'])} |")
        L += ["", f"Reading (A31): {w5['reading']}."]
    ext = [p["seed"] for p in r["matched_norm_3e-5"]["per_seed"] if p["extrapolated"]]
    if ext:
        L.append(f"\nMatched-norm RL rows extrapolated (B's norm outside C's two finals): seeds {ext}.")
    return "\n".join(L) + "\n"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--log", action="store_true")
    a = p.parse_args(argv)
    s, r = sft(), rl()
    r["matched_direct"] = rl_matched_direct()
    r["small_move"] = rl_small_move()
    r["matched_norm_1e-4"] = rl_matched_norm_1e4()
    s["track_s"] = track_s_sft()
    s["sft_seed_spread"] = sft_seed_spread()
    dest = RES / "robust"
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "robust.json").write_text(json.dumps({"sft": s, "rl": r}, indent=1) + "\n")
    md = markdown(s, r)
    (ROOT / "analysis/phase15/ROBUST.md").write_text(md)
    print(md)
    if a.log:
        D.log("A28/A29 robustness of the forgetting claims (exploratory)", {"runs": "SFT w2, w2x, w2y; RL W1, W1b"},
              {"sft": {lr: {k: s[lr][k] for k in ("matched_norm", "matched_steps", "matched_acc") if k in s[lr]}
                       | {"reading": s[lr].get("reading")} for lr in SFT_LRS},
               "sft_sign_test": s["sign_test_all_pairs"],
               "rl": {"matched_lr": {k: {q: v[q] for q in v if q != "per_seed"} for k, v in r["matched_lr"].items()},
                      "matched_norm_3e-5": {q: v for q, v in r["matched_norm_3e-5"].items() if q != "per_seed"}}},
              ["results/phase15/w2", "results/phase15/w2x", "results/phase15/w2y", "results/phase15/w1", "results/phase15/w1b"])
        strip = lambda v: {q: w for q, w in v.items() if q != "per_seed"} if isinstance(v, dict) else v
        out = {"A32.1_track_s": {k: strip(v) for k, v in (s.get("track_s") or {}).items()},
               "A32.2_rl_matched_direct": strip(r["matched_direct"]),
               "A32.5_sft_seed_spread": strip(s.get("sft_seed_spread") or {})}
        a33 = r["small_move"].get("n", 0) == 6 and r["matched_lr"].get("1e-04", {}).get("n", 0) == 6
        if a33:  # A33 is logged only once all six seeds of both parts have a result
            out |= {"A33.1_rl_small_move": strip(r["small_move"]),
                    "A33.2_rl_matched_lr_1e-4": strip(r["matched_lr"]["1e-04"]),
                    "A33.2_rl_matched_norm_1e-4": strip(r["matched_norm_1e-4"])}
        D.log("A32/A33 exploratory checks of the per-unit-move reading" if a33 else "A32 exploratory checks of the per-unit-move reading",
              {"runs": "w7 (Track S SFT), w6m" + (", w6 1e-4, w1c" if a33 else "")}, out,
              ["results/phase15/w7", "results/phase15/w6m"] + (["results/phase15/w6", "results/phase15/w1c"] if a33 else []))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
