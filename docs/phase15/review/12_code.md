# 12. Code: how each number is produced

*The functions below are copied from the committed code at build time (Python `ast`), so they are exactly what ran. Module docstrings with the full recipes are on page 1.*

## Forgetting statistics (analysis/phase15/robust.py)

**`analysis/phase15/robust.py` — `interp_at` (line 57; [on GitHub](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/phase15/robust.py#L57))**

```python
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
```

**`analysis/phase15/robust.py` — `paired` (line 69; [on GitHub](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/phase15/robust.py#L69))**

```python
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
```

**`analysis/phase15/robust.py` — `holm` (line 84; [on GitHub](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/phase15/robust.py#L84))**

```python
def holm(ps):
    """Holm-adjusted p-values for a dict name -> p."""
    order = sorted(ps, key=ps.get)
    out, run = {}, 0.0
    for i, k in enumerate(order):
        run = max(run, min(1.0, (len(order) - i) * ps[k]))
        out[k] = run
    return out
```

**`analysis/phase15/robust.py` — `binom_tail` (line 94; [on GitHub](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/phase15/robust.py#L94))**

```python
def binom_tail(k, n):
    """P(X >= k), X ~ Bin(n, 1/2)."""
    return sum(math.comb(n, j) for j in range(k, n + 1)) / 2 ** n
```

**`analysis/phase15/robust.py` — `sft` (line 99; [on GitHub](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/phase15/robust.py#L99))**

```python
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
```

**`analysis/phase15/robust.py` — `rl_runs` (line 151; [on GitHub](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/phase15/robust.py#L151))**

```python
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
```

**`analysis/phase15/robust.py` — `_loss_delta` (line 171; [on GitHub](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/phase15/robust.py#L171))**

```python
def _loss_delta(d, key):
    """post - pre of an analysis.measure loss.json (models 'pre' and 'post')."""
    try:
        return d["models"]["post"]["losses"][key] - d["models"]["pre"]["losses"][key]
    except (KeyError, TypeError):
        return None
```

**`analysis/phase15/robust.py` — `rl_norm` (line 179; [on GitHub](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/phase15/robust.py#L179))**

```python
def rl_norm(name):
    for f in list(ROOT.glob(f"results/stage4/*/{name}/steps.jsonl")) + list(RES.glob(f"*/{name}/steps.jsonl")):
        rows = [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
        at = [r for r in rows if r.get("step") == 300 and "update_norm" in r]
        if at:
            return at[-1]["update_norm"]
    return None
```

**`analysis/phase15/robust.py` — `rl_gained` (line 188; [on GitHub](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/phase15/robust.py#L188))**

```python
def rl_gained(name):
    """False when the run's step-300 pass1 is not above its step 0 by > 0.02 (unstable or no learning; A18's clause)."""
    for f in list(ROOT.glob(f"results/stage4/*/{name}/eval.jsonl")) + list(RES.glob(f"*/{name}/eval.jsonl")):
        ev = {r["step"]: r["pass1"] for r in D.read_jsonl(f)}
        if 0 in ev and 300 in ev:
            return ev[300] - ev[0] > 0.02
    return True
```

**`analysis/phase15/robust.py` — `rl` (line 204; [on GitHub](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/phase15/robust.py#L204))**

```python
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
```

**`analysis/phase15/robust.py` — `track_s_sft` (line 261; [on GitHub](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/phase15/robust.py#L261))**

```python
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
```

**`analysis/phase15/robust.py` — `rl_matched_direct` (line 294; [on GitHub](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/phase15/robust.py#L294))**

```python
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
```

**`analysis/phase15/robust.py` — `rl_small_move` (line 324; [on GitHub](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/phase15/robust.py#L324))**

```python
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
```

**`analysis/phase15/robust.py` — `rl_matched_norm_1e4` (line 347; [on GitHub](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/phase15/robust.py#L347))**

```python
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
```

## G3 and R8 (analysis/phase15/w2.py)

**`analysis/phase15/w2.py` — `forget_at` (line 46; [on GitHub](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/phase15/w2.py#L46))**

```python
def forget_at(rows, target):
    """Delta val_fwe where pass1 first reaches ``target`` (linear between eval points); 0 if pass1(0) >= target."""
    base = rows[0]["loss_val_fwe"]
    if rows[0]["pass1"] >= target:
        return 0.0
    for a, b in zip(rows, rows[1:]):
        if b["pass1"] >= target:
            f = (target - a["pass1"]) / (b["pass1"] - a["pass1"]) if b["pass1"] != a["pass1"] else 1.0
            return (a["loss_val_fwe"] + f * (b["loss_val_fwe"] - a["loss_val_fwe"])) - base
    return None
```

**`analysis/phase15/w2.py` — `r8` (line 63; [on GitHub](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/phase15/w2.py#L63))**

```python
def r8(table):
    picks = {}
    for arm in sorted({k[0] for k in table}):
        means = {lr: statistics.mean(at_step(table[(arm, lr, s)], 300, "pass1") for s in range(3))
                 for lr in LRS if all((arm, lr, s) in table for s in range(3))}
        best = max(means, key=means.get)
        note = ("1e-4 wins: 3e-4 is added once" if best == 1e-4 and 3e-4 not in means else
                "upper edge (3e-4 wins after the one extension; nothing more added)" if best == 3e-4 else
                "lower edge (1e-5 wins; nothing added)" if best == 1e-5 else "interior")
        picks[arm] = {"lr": best, "seed_mean_pass1_300": means, "note": note}
    return picks
```

**`analysis/phase15/w2.py` — `g3` (line 76; [on GitHub](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/phase15/w2.py#L76))**

```python
def g3(table, picks):
    per_seed = []
    for s in range(3):
        b, c = table[("B", picks["B"]["lr"], s)], table[("C", picks["C"]["lr"], s)]
        a_star = min(at_step(b, 300, "pass1"), at_step(c, 300, "pass1"))
        row = {"seed": s, "a_star": a_star}
        for arm in sorted({k[0] for k in table}):
            r = table[(arm, picks[arm]["lr"], s)]
            row[arm] = {"forget_matched": forget_at(r, a_star),
                        "forget_300": at_step(r, 300, "loss_val_fwe") - r[0]["loss_val_fwe"],
                        "gain": at_step(r, 300, "pass1") - r[0]["pass1"],
                        "kl_300": at_step(r, 300, "kl_exact"), "update_norm_300": at_step(r, 300, "update_norm")}
        per_seed.append(row)
    out = {"per_seed": per_seed}
    for label, key in (("matched", "forget_matched"), ("steps300", "forget_300")):
        d = [p["B"][key] - p["C"][key] for p in per_seed if p["B"][key] is not None and p["C"][key] is not None]
        m, sd, n = mean_sd(d)
        out[f"forget_B_minus_C_{label}"] = {"diffs": d, "mean": m, "sd": sd, "n": n,
                                            "exceeds_2sd": (m is not None and sd is not None and m > 2 * sd)}
    g = [p["B"]["gain"] - p["C"]["gain"] for p in per_seed]
    m, sd, n = mean_sd(g)
    half = D.tq(D.T975, n - 1) * sd / n ** 0.5
    out["gain_B_minus_C"] = {"diffs": g, "mean": m, "sd": sd, "ci95": [m - half, m + half],
                             "le0_or_within_noise": m <= 0 or (m - half) <= 0 <= (m + half)}
    fm = out["forget_B_minus_C_matched"]
    out["pass"] = bool(fm["n"] == 3 and fm["exceeds_2sd"] and out["gain_B_minus_C"]["le0_or_within_noise"])
    out["outcome"] = ("G3 PASS: at matched in-distribution accuracy B forgets more than C by > 2 paired-seed sd, "
                      "and B's gain is not above C's" if out["pass"] else
                      "G3 FAIL: " + ("B's extra forgetting at matched accuracy is not > 2 paired-seed sd"
                                     if not fm["exceeds_2sd"] else "B's gain exceeds C's beyond noise"))
    return out
```

## Decision rules R1, R3, R5, R7 (analysis/phase15/decide.py)

**`analysis/phase15/decide.py` — `r1` (line 101; [on GitHub](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/phase15/decide.py#L101))**

```python
def r1(spec, boundary):
    arms = {}
    means = {a: seed_mean(runs) for a, runs in spec["arms"].items()}
    for a, runs in spec["arms"].items():
        w = arm_window(means[a], boundary)
        dead = [signal_dead(r, boundary) for r in runs]
        w["signal_dead"] = dead
        w["flat"] = (w["rise200"] < FLAT_RISE and w["range200"] < FLAT_RANGE) or all(dead)
        arms[a] = w
    pairs = {}
    for x, y in spec.get("pairs", []):
        common = sorted(set(means[x]) & set(means[y]))
        gap = {s: means[x][s] - means[y][s] for s in common}
        steps = window_steps(gap, boundary)
        slope, sigma, se = ols(steps, [gap[s] for s in steps])
        pairs[f"{x}-{y}"] = {"gap": gap.get(boundary), "gaprise200": slope * WINDOW, "sigma_hat": sigma,
                             "settled": abs(slope * WINDOW) < SETTLED,
                             "catch_up_steps": (abs(gap[boundary]) / abs(slope)) if slope and boundary in gap else None}
    stop = all(a["flat"] for a in arms.values()) and all(p["settled"] for p in pairs.values())
    outcome = "stop: saturated" if stop else ("cap reached: not saturated at 1,500 steps" if boundary >= CAP
                                              else "continue: another 300 steps")
    return {"set": spec.get("name"), "boundary": boundary, "arms": arms, "pairs": pairs, "outcome": outcome,
            "saturated": stop}
```

**`analysis/phase15/decide.py` — `r3` (line 138; [on GitHub](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/phase15/decide.py#L138))**

```python
def r3(new_runs, base_runs, step=300):
    new = statistics.fmean(curve(r)[step] for r in new_runs)
    base = statistics.fmean(curve(r)[step] for r in base_runs)
    delta = new - base
    outcome = ("move the pick up (amendment; run the next grid point)" if delta > R3_BAND else
               "keep the pick; the new point is the edge check" if delta >= -R3_BAND else
               "keep the pick; it is interior")
    return {"step": step, "mean_new": new, "mean_base": base, "delta": delta, "band": R3_BAND, "outcome": outcome}
```

**`analysis/phase15/decide.py` — `paired` (line 148; [on GitHub](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/phase15/decide.py#L148))**

```python
def paired(xs, bs, step):
    d = [curve(x)[step] - curve(b)[step] for x, b in zip(xs, bs)]
    n = len(d)
    mean = statistics.fmean(d)
    sd = statistics.stdev(d) if n > 1 else math.nan
    return d, n, mean, sd
```

**`analysis/phase15/decide.py` — `r5` (line 156; [on GitHub](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/phase15/decide.py#L156))**

```python
def r5(xs, bs, step, margin=R5_MARGIN):
    d, n, mean, sd = paired(xs, bs, step)
    half = tq(T95, n - 1) * sd / math.sqrt(n)
    lo, hi = mean - half, mean + half
    if n < 6:
        outcome = f"underpowered at n = {n} (no verdict; R5 is read once at n = 6)"
    elif -margin < lo and hi < margin:
        outcome = "equivalent"
    elif lo > 0 or hi < 0:
        outcome = ("non-equivalent" if (lo >= margin or hi <= -margin) else "X - B != 0") + f" ({'+' if mean > 0 else '-'})"
    else:
        outcome = f"not equivalent at +-{margin}; |difference| <= {max(abs(lo), abs(hi)):.4f}"
    return {"step": step, "per_seed": d, "n": n, "mean": mean, "sd": sd, "ci90": [lo, hi], "margin": margin,
            "outcome": outcome}
```

**`analysis/phase15/decide.py` — `r7` (line 177; [on GitHub](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/phase15/decide.py#L177))**

```python
def r7(hw_pairs, rlseed_groups):
    hw = {f"{o}|{r}": final(r) - final(o) for o, r in hw_pairs}
    rs = {}
    for name, runs in rlseed_groups.items():
        vals = [final(r) for r in runs]
        rs[name] = {"finals": vals, "sd": statistics.stdev(vals) if len(vals) > 1 else math.nan}
    fail = any(abs(v) > R7_HW for v in hw.values()) or any(g["sd"] > R7_RLSEED for g in rs.values())
    var_rl = statistics.fmean(g["sd"] ** 2 for g in rs.values()) if rs else math.nan
    return {"hardware_diffs": hw, "rl_seed": rs, "pooled_rl_var": var_rl, "fail": fail,
            "outcome": ("G6 fail: pooled CIs everywhere (A4: not a NO-GO by itself)" if fail
                        else "G6 pass: Phase 1 CIs stand; decomposition reported")}
```

## Dose mediation (analysis/phase15/mediation.py)

**`analysis/phase15/mediation.py` — `partial` (line 80; [on GitHub](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/phase15/mediation.py#L80))**

```python
def partial(x, y, z):
    rx, ry, rz = ranks(x), ranks(y), ranks(z)
    rxy, rxz, ryz = pearson(rx, ry), pearson(rx, rz), pearson(ry, rz)
    r = (rxy - rxz * ryz) / math.sqrt((1 - rxz ** 2) * (1 - ryz ** 2))
    df = len(x) - 3
    t = r * math.sqrt(df / (1 - r * r))
    return {"rho": r, "t": t, "df": df, "p": t_two_sided_p(t, df)}
```

**`analysis/phase15/mediation.py` — `stratified` (line 124; [on GitHub](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/phase15/mediation.py#L124))**

```python
def stratified(pts, draws=10000, seed=4242):
    """A29.4: seed-stratified dose test. Residuals of final pass@1 on pre-RL pass@1 with seed fixed effects (OLS),
    Spearman of dose with the residuals; p from permuting dose within each seed (``draws`` draws, two-sided). Also the
    raw within-seed dose effect (final minus its seed mean). None when a seed has fewer than 3 points."""
    import random
    by = {}
    for q in pts:
        by.setdefault(q["seed"], []).append(q)
    if not by or min(len(v) for v in by.values()) < 3:
        return None
    # OLS with seed intercepts: demean final and pre within seed, slope from the pooled demeaned values
    dm = []
    for v in by.values():
        mf, mp = sum(q["final"] for q in v) / len(v), sum(q["pre_pass1"] for q in v) / len(v)
        dm += [(q, q["final"] - mf, q["pre_pass1"] - mp) for q in v]
    sxx = sum(x * x for _, _, x in dm)
    b = sum(y * x for _, y, x in dm) / sxx if sxx > 0 else 0.0
    order = [q for q, _, _ in dm]
    resid = [y - b * x for _, y, x in dm]
    raw = [y for _, y, _ in dm]
    dose = [q["dose"] for q in order]

    def rho(d, e):
        return pearson(ranks(d), ranks(e))
    obs_r, obs_raw = rho(dose, resid), rho(dose, raw)
    groups = {}
    for i, q in enumerate(order):
        groups.setdefault(q["seed"], []).append(i)
    rng = random.Random(seed)
    hit_r = hit_raw = 0
    for _ in range(draws):
        d = dose[:]
        for idx in groups.values():
            vals = [dose[i] for i in idx]
            rng.shuffle(vals)
            for i, v in zip(idx, vals):
                d[i] = v
        hit_r += abs(rho(d, resid)) >= abs(obs_r) - 1e-12
        hit_raw += abs(rho(d, raw)) >= abs(obs_raw) - 1e-12
    return {"n": len(pts), "seeds": len(by), "slope_on_pre_pass1": b,
            "rho_dose_resid": obs_r, "p_perm_resid": (hit_r + 1) / (draws + 1),
            "rho_dose_within_seed": obs_raw, "p_perm_within_seed": (hit_raw + 1) / (draws + 1), "draws": draws}
```

## RL update and logging (rl/grpo.py)

**`rl/grpo.py` — `group_advantages` (line 168; [on GitHub](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/rl/grpo.py#L168))**

```python
def group_advantages(rewards):
    """Dr. GRPO advantages: reward minus its group's mean, no std normalisation."""
    return [[r - sum(row) / len(row) for r in row] for row in rewards]
```

**`rl/grpo.py` — `policy_loss` (line 173; [on GitHub](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/rl/grpo.py#L173))**

```python
def policy_loss(logp, old_logp, adv, normaliser, clip, ref_logp=None, kl_coef=0.0):
    """(this micro-batch's share of the step loss, number of tokens where the clip binds).

    All arguments are 1-D over the micro-batch's completion tokens (``adv`` is
    each sequence's advantage repeated over its tokens). Token losses are summed
    and divided by ``normaliser`` = sequences per step × max_new_tokens, a
    constant: summing the micro-batches gives the Dr.-GRPO loss of the step.
    """
    import torch
    ratio = torch.exp(logp - old_logp)
    unclipped = ratio * adv
    clipped = torch.clamp(ratio, 1.0 - clip, 1.0 + clip) * adv
    per_token = -torch.minimum(unclipped, clipped)
    if kl_coef:
        delta = ref_logp - logp
        per_token = per_token + kl_coef * (torch.exp(delta) - delta - 1.0)
    return per_token.sum() / normaliser, int((clipped < unclipped).sum())
```

**`rl/grpo.py` — `optimise` (line 217; [on GitHub](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/rl/grpo.py#L217))**

```python
def optimise(policy, ref, opt, scaler, prompts, completions, advantages, cfg, step, use_amp, pad_id):
    """One RL step's update over all rollouts (micro-batched, accumulated); returns the step's training metrics."""
    import torch
    device = next(policy.parameters()).device
    seqs = [(prompts[i], completions[i][j], advantages[i][j])
            for i in range(len(prompts)) for j in range(len(completions[i]))]
    order = sorted(range(len(seqs)), key=lambda k: len(seqs[k][0]) + len(seqs[k][1]))
    chunks = [order[s:s + cfg["micro_batch"]] for s in range(0, len(order), cfg["micro_batch"])]
    normaliser = cfg["prompts_per_step"] * cfg["group_size"] * cfg["max_new_tokens"]
    if len(seqs) != cfg["prompts_per_step"] * cfg["group_size"]:
        raise AssertionError(f"{len(seqs)} rollouts, expected {cfg['prompts_per_step'] * cfg['group_size']}")
    lr = lr_at(step, cfg)
    for group in opt.param_groups:
        group["lr"] = lr
    olds, refs = {}, {}
    sums = {"k3": 0.0, "k1": 0.0, "entropy": 0.0, "tokens": 0}
    losses, grad_norms, clipped, skipped = [], [], 0, 0
    for iteration in range(cfg["updates_per_batch"]):
        opt.zero_grad(set_to_none=True)
        total = 0.0
        for ci, chunk in enumerate(chunks):
            p = [seqs[k][0] for k in chunk]
            c = [seqs[k][1] for k in chunk]
            lengths = torch.tensor([len(x) for x in c], device=device)
            adv = torch.repeat_interleave(torch.tensor([seqs[k][2] for k in chunk], device=device), lengths)
            logp, ent = completion_logprobs(policy, p, c, pad_id, use_amp, entropy=iteration == 0)
            if iteration == 0:
                old = logp.detach()
                with torch.no_grad():
                    ref_lp, _ = completion_logprobs(ref, p, c, pad_id, use_amp)
                delta = (ref_lp - old).double()
                sums["k3"] += float((torch.exp(delta) - delta - 1.0).sum())
                sums["k1"] += float((-delta).sum())
                sums["entropy"] += float(ent.double().sum())
                sums["tokens"] += int(lengths.sum())
                if cfg["updates_per_batch"] > 1:
                    olds[ci], refs[ci] = old, ref_lp
            else:
                old, ref_lp = olds[ci], refs[ci]
            loss, n_clipped = policy_loss(logp, old, adv, normaliser, cfg["clip"], ref_lp, cfg["kl_coef"])
            (scaler.scale(loss) if scaler else loss).backward()
            total += float(loss.detach())
            clipped += n_clipped
        if scaler:
            scaler.unscale_(opt)
        grad_norm = float(torch.nn.utils.clip_grad_norm_(policy.parameters(), cfg["grad_clip"]))
        if scaler:
            before = scaler.get_scale()
            scaler.step(opt)  # skips the update itself when a gradient is inf/nan
            scaler.update()
            skipped += int(scaler.get_scale() < before)
        elif math.isfinite(grad_norm) and math.isfinite(total):
            opt.step()
        else:
            skipped += 1
        losses.append(total)
        grad_norms.append(grad_norm)
    with torch.no_grad():
        sq = sum(float(((a.float() - b.float()) ** 2).sum()) for a, b in zip(policy.parameters(), ref.parameters()))
    tokens = max(sums["tokens"], 1)
    return {"lr": lr, "loss": _finite(losses[0]), "grad_norm": _finite(statistics.mean(grad_norms)),
            "skipped": skipped, "grad_scale": scaler.get_scale() if scaler else None,
            "entropy": sums["entropy"] / tokens, "kl": sums["k3"] / tokens, "kl_k1": sums["k1"] / tokens,
            "clip_frac": clipped / (tokens * cfg["updates_per_batch"]), "update_norm": math.sqrt(sq)}
```

## SFT loss (sft/sft.py)

**`sft/sft.py` — `sft_loss` (line 97; [on GitHub](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/sft/sft.py#L97))**

```python
def sft_loss(policy, examples, pad_id, use_amp, micro, scaler):
    """Backward of the step's mean solution-token CE (micro-batched); returns (loss, tokens)."""
    import torch
    device = next(policy.parameters()).device
    total_tokens = sum(len(ids) - n_prompt for ids, n_prompt in examples)
    loss_sum = 0.0
    order = sorted(range(len(examples)), key=lambda i: len(examples[i][0]))
    for s in range(0, len(order), micro):
        chunk = [examples[i] for i in order[s:s + micro]]
        width = max(len(ids) for ids, _ in chunk)
        ids = torch.full((len(chunk), width), pad_id, dtype=torch.long)
        mask = torch.zeros((len(chunk), width), dtype=torch.long)
        targets = torch.full((len(chunk), width), -100, dtype=torch.long)
        for r, (row, n_prompt) in enumerate(chunk):
            t = torch.tensor(row, dtype=torch.long)
            ids[r, :len(row)] = t
            mask[r, :len(row)] = 1
            targets[r, n_prompt - 1:len(row) - 1] = t[n_prompt:]
        with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            logits = policy(input_ids=ids.to(device), attention_mask=mask.to(device), use_cache=False).logits
        ce = torch.nn.functional.cross_entropy(logits.float().reshape(-1, logits.shape[-1]),
                                               targets.to(device).reshape(-1), ignore_index=-100, reduction="sum")
        loss = ce / total_tokens
        (scaler.scale(loss) if scaler else loss).backward()
        loss_sum += float(loss.detach())
    return loss_sum, total_tokens
```

## Held-out loss measurement (analysis/measure/common.py)

**`analysis/measure/common.py` — `val_loss_set` (line 106; [on GitHub](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/measure/common.py#L106))**

```python
def val_loss_set(eval_dir, n_batches, batch_size, seq, vocab_size, seed=VAL_SEED, name="val_mix"):
    import torch
    from train.pretrain import TokenStream
    stream = TokenStream(str(eval_dir), vocab_size, seq, seed)
    batches = []
    for k in range(n_batches):
        ids = stream.batch(k, batch_size)
        if int(ids.max()) >= vocab_size:
            raise SystemExit(f"{eval_dir} has token ids >= the model vocab {vocab_size}")
        targets = torch.cat([ids[:, 1:], torch.full((ids.shape[0], 1), -100, dtype=ids.dtype)], dim=1)
        batches.append((ids, targets))
    return LossSet(name, batches, {"source": str(eval_dir), "seed": seed, "seq": seq, "batch_size": batch_size})
```

**`analysis/measure/common.py` — `loss_terms` (line 197; [on GitHub](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/measure/common.py#L197))**

```python
def loss_terms(model, loss_set, device, micro):
    """Callable yielding the scalar pieces sum_CE(micro-batch) / N; their sum is L(theta)."""
    def terms():
        for ids, targets in micro_batches(loss_set, micro):
            yield summed_ce(model, ids.to(device), targets.to(device)) / loss_set.n_targets
    return terms
```

**`analysis/measure/common.py` — `mean_loss` (line 205; [on GitHub](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/measure/common.py#L205))**

```python
def mean_loss(model, loss_set, device, micro):
    """L(theta) as a Python float (no graph)."""
    import torch
    total = 0.0
    with torch.no_grad():
        for ids, targets in micro_batches(loss_set, micro):
            total += float(summed_ce(model, ids.to(device), targets.to(device)).double())
    return total / loss_set.n_targets
```

## Pretraining LR schedule (train/pretrain.py)

**`train/pretrain.py` — `lr_at` (line 50; [on GitHub](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/train/pretrain.py#L50))**

```python
def lr_at(tokens, cfg):
    """Warmup, then constant, then an optional decay window measured in tokens.

    decay_start_tokens=None gives a constant schedule (arms A and C). A window
    from decay_start_tokens to total_tokens gives B (linear to 0), B' (1-sqrt),
    E (late start) and F (decay_floor=0.1).
    """
    peak, warm = cfg["peak_lr"], cfg["warmup_tokens"]
    if warm and tokens < warm:
        return peak * tokens / warm
    start = cfg.get("decay_start_tokens")
    if start is None or tokens < start:
        return peak
    span = max(cfg["total_tokens"] - start, 1)
    frac = min((tokens - start) / span, 1.0)
    shape = 1.0 - math.sqrt(frac) if cfg.get("decay_shape") == "1-sqrt" else 1.0 - frac
    floor = cfg.get("decay_floor", 0.0)
    return peak * (floor + (1.0 - floor) * shape)
```
