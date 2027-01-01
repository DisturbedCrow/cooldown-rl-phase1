# 8. Code: how each Paper C number is produced

*Copied from the committed code at build time (Python `ast`).*

## Paper C tables (analysis/phase16/paperc.py)

**`analysis/phase16/paperc.py` — `paired_t` (line 47; [on GitHub](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/phase16/paperc.py#L47))**

```python
def paired_t(diffs):
    n = len(diffs)
    if n < 2:
        return {"n": n, "mean": diffs[0] if diffs else None}
    m, sd = statistics.fmean(diffs), statistics.stdev(diffs)
    half = D.tq(D.T975, n - 1) * sd / math.sqrt(n)
    return {"n": n, "mean": m, "sd": sd, "ci95": [m - half, m + half], "positive": sum(d > 0 for d in diffs)}
```

**`analysis/phase16/paperc.py` — `r1_series` (line 56; [on GitHub](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/phase16/paperc.py#L56))**

```python
def r1_series(arms, pairs, name):
    out = []
    for b in BOUNDARIES:
        if not all(reached(r, b) for runs in arms.values() for r in runs):
            break
        res = D.r1({"name": name, "arms": {a: [str(r) for r in rs] for a, rs in arms.items()}, "pairs": pairs}, b)
        out.append(res)
        if res["saturated"]:
            break
    return out
```

**`analysis/phase16/paperc.py` — `p31` (line 68; [on GitHub](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/phase16/paperc.py#L68))**

```python
def p31():
    seeds = [s for s in range(6) if all((r / "eval.jsonl").exists() for r in main_set_runs(s).values())]
    s35 = [s for s in (3, 4, 5) if s in seeds]
    arms35 = {a: [main_set_runs(s)[a] for s in s35] for a in "ABC"}
    r1 = r1_series(arms35, [("B", "A"), ("B", "C"), ("C", "A")], "P3.1 seeds 3-5") if s35 else []
    at = {}
    for step in (300, 1500):
        rows = []
        for s in seeds:
            runs = main_set_runs(s)
            c = {a: D.curve(r).get(step) for a, r in runs.items()}
            if None not in c.values():
                rows.append({"seed": s, **c})
        at[step] = {"per_seed": rows, "B-A": paired_t([r["B"] - r["A"] for r in rows]),
                    "C-A": paired_t([r["C"] - r["A"] for r in rows]), "B-C": paired_t([r["B"] - r["C"] for r in rows]),
                    "deduction_(B-A)-(C-A)": paired_t([(r["B"] - r["A"]) - (r["C"] - r["A"]) for r in rows])}
    return {"seeds": seeds, "r1_seeds_3_5": r1, "at": at}
```

**`analysis/phase16/paperc.py` — `p32` (line 101; [on GitHub](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/phase16/paperc.py#L101))**

```python
def p32():
    seeds = [s for s in (0, 1, 2) if all((r / "eval.jsonl").exists() for r in x1_runs(s).values())]
    if not seeds:
        return {"seeds": []}
    arms = {a: [x1_runs(s)[a] for s in seeds] for a in "ABC"}
    r1 = r1_series(arms, [("B", "A"), ("B", "C"), ("C", "A")], "P3.2 X1")
    r2 = []
    for b in [x["boundary"] for x in r1]:
        for s in seeds:
            for a, run in x1_runs(s).items():
                p64 = prerl_x1(s, a)
                if p64 is not None:
                    r2.append(D.r2(run, b, p64))
    means = {a: D.seed_mean([str(r) for r in rs]) for a, rs in arms.items()}
    gaps = {p: {st: means[p[0]][st] - means[p[2]][st] for st in sorted(set(means[p[0]]) & set(means[p[2]]))}
            for p in ("B-A", "B-C", "C-A")}
    reading = None
    if r1:
        last = r1[-1]
        g = {k: v["gap"] for k, v in last["pairs"].items()}
        if last["saturated"]:
            reading = "closes" if abs(g["B-A"]) <= 0.03 and abs(g["B-C"]) <= 0.03 else "persists"
        elif last["boundary"] >= 1500:
            reading = "is unsaturated at the cap"
    curves = {}  # the X1 gap curves: per-seed paired gaps at each boundary
    for step in BOUNDARIES:
        rows = []
        for s in seeds:
            c = {a: D.curve(r).get(step) for a, r in x1_runs(s).items()}
            if None not in c.values():
                rows.append({"seed": s, **c})
        if rows:
            curves[step] = {"per_seed": rows, "B-A": paired_t([r["B"] - r["A"] for r in rows]),
                            "B-C": paired_t([r["B"] - r["C"] for r in rows]), "C-A": paired_t([r["C"] - r["A"] for r in rows])}
    return {"seeds": seeds, "r1": r1, "r2": r2, "gaps": gaps, "reading": reading, "init_check": x1_init_check(),
            "curves": curves,
            "r2_note": None if r2 else "pre-RL pass@64 on X1 not measured yet: R2 not evaluable"}
```

**`analysis/phase16/paperc.py` — `x1_init_check` (line 140; [on GitHub](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/phase16/paperc.py#L140))**

```python
def x1_init_check():
    """P3.2: each finished X1 run's run.init_sha256 must equal its Phase 1 X1 run's (results/stage4/azure/rl-x1-*)."""
    out = {}
    for s in (0, 1, 2):
        for a, run in x1_runs(s).items():
            cfg, ref = run / "config.json", ROOT / "results/stage4/azure" / run.name.replace("rl-p16-x1-", "rl-x1-") / "config.json"
            if not cfg.exists():
                continue
            mine = json.loads(cfg.read_text()).get("run", {}).get("init_sha256")
            theirs = json.loads(ref.read_text()).get("run", {}).get("init_sha256") if ref.exists() else None
            out[run.name] = {"init_sha256": mine, "phase1": theirs, "match": mine is not None and mine == theirs}
    return out
```

**`analysis/phase16/paperc.py` — `p33` (line 162; [on GitHub](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/phase16/paperc.py#L162))**

```python
def p33():
    seeds = [s for s in range(6) if (d_runs(s) / "eval.jsonl").exists()]
    if not seeds:
        return {"seeds": []}
    r1 = r1_series({"D": [d_runs(s) for s in seeds]}, [], "P3.3 D")
    sat = r1[-1]["boundary"] if r1 and (r1[-1]["saturated"] or r1[-1]["boundary"] >= 1500) else None
    tost = None
    if sat and len(seeds) == 6:
        tost = D.r5([str(d_runs(s)) for s in range(6)], [str(b_runs(s)) for s in range(6)], sat)
    return {"seeds": seeds, "r1": r1, "saturation_step": sat, "tost_D_minus_B": tost}
```

**`analysis/phase16/paperc.py` — `p34` (line 174; [on GitHub](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/phase16/paperc.py#L174))**

```python
def p34():
    rows = []
    for f in sorted(R16.glob("fm/p16-fm-p34-*/*/fm.json")):
        d = json.loads(f.read_text())
        if not d.get("ok"):
            continue
        m = f.parent
        pk = json.loads((m / "passk/passk_after.json").read_text()) if (m / "passk/passk_after.json").exists() else {}
        rows.append({"run": d["name"], "step": d["step"], "norm": d["norm"], "dfwe_L32": loss_delta(m / "loss32.json"),
                     "dfwe_L512": loss_delta(m / "loss.json"), "kl": kl_from_passk(m / "passk/passk_after.json"),
                     **{k: pk.get("overall", {}).get(k) for k in ("pass1", "pass8", "pass64", "pass1_greedy")}})
    return {"rows": rows}
```

## R1, R2, R5 (analysis/phase15/decide.py)

**`analysis/phase15/decide.py` — `seed_mean` (line 61; [on GitHub](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/phase15/decide.py#L61))**

```python
def seed_mean(runs, key="pass1"):
    """{step: mean over runs} on the steps every run has."""
    curves = [curve(r, key) for r in runs]
    common = set.intersection(*(set(c) for c in curves)) if curves else set()
    return {s: statistics.fmean(c[s] for c in curves) for s in sorted(common)}
```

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

**`analysis/phase15/decide.py` — `r2` (line 126; [on GitHub](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/phase15/decide.py#L126))**

```python
def r2(run, boundary, prerl_pass64):
    rows = {int(r["step"]): r for r in read_jsonl(Path(run) / "steps.jsonl")}
    last = [rows[s] for s in range(boundary - 24, boundary + 1) if s in rows]
    ent = statistics.fmean(r["entropy"] for r in last)
    zero = statistics.fmean(r["zero_adv_group_frac"] for r in last)
    p1 = curve(run).get(boundary)
    clauses = {"entropy_below_0.005": ent < 0.005, "pass1_below_pass64_minus_0.10": p1 < prerl_pass64 - 0.10,
               "zero_adv_above_0.80": zero > 0.80}
    return {"run": str(run), "boundary": boundary, "entropy_mean25": ent, "zero_adv_mean25": zero, "pass1": p1,
            "prerl_pass64": prerl_pass64, "clauses": clauses, "collapsed": all(clauses.values())}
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

## RL (rl/grpo.py)

**`rl/grpo.py` — `group_advantages` (line 172; [on GitHub](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/rl/grpo.py#L172))**

```python
def group_advantages(rewards):
    """Dr. GRPO advantages: reward minus its group's mean, no std normalisation."""
    return [[r - sum(row) / len(row) for r in row] for row in rewards]
```

**`rl/grpo.py` — `policy_loss` (line 184; [on GitHub](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/rl/grpo.py#L184))**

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

**`rl/grpo.py` — `optimise` (line 233; [on GitHub](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/rl/grpo.py#L233))**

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

**`rl/grpo.py` — `evaluate` (line 313; [on GitHub](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/rl/grpo.py#L313))**

```python
def evaluate(generator, evalset, eval_prompts, tokenizer, cfg, step, eos_id):
    """pass@1 greedy, pass@1 and pass@8 at eval_temperature from eval_samples samples, overall and per task."""
    m, n = cfg["max_new_tokens"], cfg["eval_samples"]
    marker = P.marker_of(cfg["task_config"])
    greedy = generator.generate(eval_prompts, 1, 0.0, m, seed=0)
    sampled = generator.generate(eval_prompts, n, cfg["eval_temperature"], m, seed_of(cfg["eval_seed"], "eval"))
    rows = []
    for problem, g, s in zip(evalset, greedy, sampled):
        ok = verify.correct(tokenizer.decode(g[0], skip_special_tokens=True), problem["answer"], marker)
        c = sum(verify.correct(tokenizer.decode(x, skip_special_tokens=True), problem["answer"], marker) for x in s)
        rows.append((f"{problem['kind']}-{problem['size']}", ok, c))

    def summary(subset):
        return {"pass1_greedy": sum(r[1] for r in subset) / len(subset),
                "pass1": statistics.mean(pass_at_k(n, r[2], 1) for r in subset),
                "pass8": statistics.mean(pass_at_k(n, r[2], 8) for r in subset), "problems": len(subset)}

    keys = sorted({r[0] for r in rows})
    sampled_stats = completion_stats([x for s in sampled for x in s], m, eos_id)
    greedy_stats = completion_stats([g[0] for g in greedy], m, eos_id)
    return {"step": step, **summary(rows), "samples": n, "temperature": cfg["eval_temperature"],
            **{f"sampled_{k}": v for k, v in sampled_stats.items()},
            **{f"greedy_{k}": v for k, v in greedy_stats.items()},
            "by_task": {k: summary([r for r in rows if r[0] == k]) for k in keys}}
```

## Final measurements (`tools/p16_final_measure.py`)

**`tools/p16_final_measure.py` — `norm_and_sha` (line 47; [on GitHub](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/tools/p16_final_measure.py#L47))**

```python
def norm_and_sha(init, final):
    import torch
    from rl.policy import state_sha256
    from train.load import load_model
    m0, _ = load_model(init, device="cpu", dtype=torch.float32)
    m1, _ = load_model(final, device="cpu", dtype=torch.float32)
    p1 = dict(m1.named_parameters())
    sq = sum(float((p1[n].detach() - p.detach()).double().pow(2).sum()) for n, p in m0.named_parameters())
    return math.sqrt(sq), state_sha256(m0)
```

**`tools/p16_final_measure.py` — `main` (line 58; [on GitHub](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/tools/p16_final_measure.py#L58))**

```python
def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--plan", required=True)
    p.add_argument("--only")
    p.add_argument("--out", required=True)
    p.add_argument("--valmix_n", default=str(Path.home() / "p15data/data/N/val_mix"))
    p.add_argument("--valfwe_n", default=str(Path.home() / "p15data/data/N/val_fwe"))
    p.add_argument("--vllm_mem", default="0.08")
    args = p.parse_args(argv)
    plan = json.loads((ROOT / args.plan if not Path(args.plan).is_absolute() else Path(args.plan)).read_text())
    items = plan["items"]
    if args.only:
        items = [it for it in items if it["name"] in args.only.split(",")]
    from tools import colab_prerl as fetch
    if not Path(args.valmix_n).exists():
        fetch.WORK = Path(args.valmix_n).parents[2]
        fetch.valmix()
    if not sorted(Path(args.valfwe_n).glob("*.bin")):
        from huggingface_hub import hf_hub_download
        Path(args.valfwe_n).mkdir(parents=True, exist_ok=True)
        shutil.copyfile(hf_hub_download(HUB, "data/N/val_fwe/fineweb_edu_000.bin"),
                        Path(args.valfwe_n) / "fineweb_edu_000.bin")
    want = "a24a08f8a429cce54165c60c4f170da413c43b3643aa96560e158b2e93b6a138"
    if [W.sha256(f) for f in sorted(Path(args.valfwe_n).glob("*.bin"))] != [want]:
        raise SystemExit(f"{args.valfwe_n}: not the Stage 1 val_fwe shard")
    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    work = Path.home() / "p16work/fm" / out.name  # per job: a sibling job's cleanup never touches these files
    status = 0
    for item in items:
        mine = out / item["name"]
        if (mine / "fm.json").exists() and json.loads((mine / "fm.json").read_text()).get("ok"):
            print("skip", item["name"], flush=True)
            continue
        logs = mine / "logs"
        logs.mkdir(parents=True, exist_ok=True)
        step = item.get("step", 300)
        rec = {"name": item["name"], "step": step, "host": os.uname().nodename,
               "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "steps": {}}
        final, src, downloaded = fetch_step(item, step, work, logs)
        if final is None:
            rec.update({"ok": False, "missing": src})
            (mine / "fm.json").write_text(json.dumps(rec, indent=1) + "\n")
            print("MISSING", item["name"], src, flush=True)
            status = 1
            continue
        if item.get("init_sha256") == "hub-config":  # a run pushed by its lane: its config.json on the Hub
            from huggingface_hub import hf_hub_download
            cfg = json.loads(Path(hf_hub_download(HUB, f"runs/{item['name']}/config.json", force_download=True)).read_text())
            item = {**item, "init_sha256": cfg["run"]["init_sha256"]}
        init = W.init_path(item)
        norm, sha0 = norm_and_sha(init, final)
        rec.update({"final": {"source": src, "path": str(final),
                              "model_safetensors_sha256": W.sha256(final / "model.safetensors")},
                    "init": {"path": str(init), "state_sha256": sha0}, "norm": norm,
                    "init_sha256_expected": item.get("init_sha256")})
        if item.get("init_sha256") and item["init_sha256"] != sha0:
            rec.update({"ok": False, "error": f"init_sha256 {item['init_sha256']} != {sha0}"})
            (mine / "fm.json").write_text(json.dumps(rec, indent=1) + "\n")
            status = 1
            continue
        base = [sys.executable, "-m", "analysis.measure.run", "--models", f"pre={init}", f"post={final}",
                "--measures", "loss", "--seq", "1024", "--micro_batch", "4", "--fwe_dir", args.valfwe_n]
        c32 = base + ["--loss_sets", "val_fwe", "--batches", "2", "--batch_size", "16", "--out", str(mine / "loss32.json")]
        rec["steps"]["loss32"] = (0, "kept") if W.finished(mine / "loss32.json") else W.run(c32, logs / "loss32.log")
        if item.get("l512"):
            c512 = base + ["--loss_sets", "val_mix", "val_fwe", "tasks", "--eval_dir", args.valmix_n, "--batches", "32",
                           "--batch_size", "16", "--task_examples", "512", "--task_marker", "####",
                           "--out", str(mine / "loss.json")]
            rec["steps"]["loss512"] = (0, "kept") if W.finished(mine / "loss.json") else W.run(c512, logs / "loss.log")
        pk = [sys.executable, "-m", "rl.passk_after", "--model", str(final), "--task-config", item["task_config"],
              "--backend", "vllm", "--out", str(mine / "passk"), "--n", "64", "--ref", str(init),
              "--set", f"vllm_gpu_memory_utilization={args.vllm_mem}"]
        rec["steps"]["passk"] = (0, "kept") if (mine / "passk/passk_after.json").exists() else W.run(pk, logs / "passk.log")
        rec["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        rec["ok"] = all(code == 0 for code, _ in rec["steps"].values())
        status = status or (0 if rec["ok"] else 1)
        (mine / "fm.json").write_text(json.dumps(rec, indent=1) + "\n")
        print("done", item["name"], rec["steps"], flush=True)
        if downloaded:  # the whole per-job download cache (snapshot links and their blobs)
            shutil.rmtree(work, ignore_errors=True)
    return status
```
