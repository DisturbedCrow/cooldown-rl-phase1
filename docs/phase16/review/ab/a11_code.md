# 11. Code: how each number is produced (Parts 1 and 2)

*Copied from the committed code at build time (Python `ast`), so it is exactly what ran.*

## Curvature (analysis/measure/curvature.py)

**`analysis/measure/curvature.py` — `assert_no_hub_kernels` (line 61; [on GitHub](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/measure/curvature.py#L61))**

```python
def assert_no_hub_kernels(model):
    """SystemExit if hub kernels were swapped into ``model`` (its HVPs would be wrong)."""
    if getattr(model, "use_kernels", False) or getattr(model, "_use_kernels", False):
        raise SystemExit("model has hub kernels swapped in (transformers use_kernels); its HVPs would be wrong")
```

**`analysis/measure/curvature.py` — `hvp_selfcheck` (line 67; [on GitHub](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/measure/curvature.py#L67))**

```python
def hvp_selfcheck(params, loss_terms, seed=123, eps=1e-4, rtol=0.01):
    """v^T H v by double backprop against the central difference v^T (g(θ+εv) - g(θ-εv)) / 2ε, on the first piece.

    First-order backprop only on the difference side, so a broken double backward shows as a mismatch. Parameters
    are restored exactly (added back from saved copies)."""
    import itertools
    import torch
    first = lambda: itertools.islice(loss_terms(), 1)  # noqa: E731
    gen = torch.Generator(device=params[0].device).manual_seed(seed)
    v = [torch.randn(p.shape, device=p.device, generator=gen, dtype=p.dtype) for p in params]
    t = time.time()
    vhv = sum((h.double() * x.double()).sum() for h, x in zip(hvp(params, first, v), v)).item()

    def grad():
        out = [torch.zeros_like(p) for p in params]
        for term in first():
            for o, g in zip(out, torch.autograd.grad(term, params, allow_unused=True)):
                if g is not None:
                    o += g
        return out
    saved = [p.detach().clone() for p in params]
    with torch.no_grad():
        for p, x in zip(params, v):
            p.add_(eps * x)
    gp = grad()
    with torch.no_grad():
        for p, x, s0 in zip(params, v, saved):
            p.copy_(s0).sub_(eps * x)
    gm = grad()
    with torch.no_grad():
        for p, s0 in zip(params, saved):
            p.copy_(s0)
    fd = sum(((a.double() - b.double()) * x.double()).sum() for a, b, x in zip(gp, gm, v)).item() / (2 * eps)
    rel = abs(vhv - fd) / max(abs(fd), 1e-12)
    return {"vHv": vhv, "fd": fd, "rel_err": rel, "eps": eps, "rtol": rtol, "ok": rel <= rtol,
            "seconds": time.time() - t}
```

**`analysis/measure/curvature.py` — `hvp` (line 114; [on GitHub](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/measure/curvature.py#L114))**

```python
def hvp(params, loss_terms, vec):
    """H v for the loss sum(loss_terms()), accumulated piece by piece (exact)."""
    import torch
    out = [torch.zeros_like(p) for p in params]
    for term in loss_terms():
        grads = torch.autograd.grad(term, params, create_graph=True, allow_unused=True)
        pairs = [(g, v) for g, v in zip(grads, vec) if g is not None]
        dot = sum((g * v).sum() for g, v in pairs)
        if not getattr(dot, "requires_grad", False):  # loss linear in theta for this piece
            continue
        hv = torch.autograd.grad(dot, params, allow_unused=True)
        for o, h in zip(out, hv):
            if h is not None:
                o.add_(h.detach())
        del grads, pairs, dot, hv
    return out
```

**`analysis/measure/curvature.py` — `rademacher` (line 137; [on GitHub](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/measure/curvature.py#L137))**

```python
def rademacher(params, gen):
    import torch
    return [(torch.randint(0, 2, p.shape, generator=gen, dtype=torch.int8).to(torch.float32) * 2 - 1)
            .to(device=p.device, dtype=p.dtype) for p in params]
```

**`analysis/measure/curvature.py` — `top_eigenvalue` (line 166; [on GitHub](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/measure/curvature.py#L166))**

```python
def top_eigenvalue(params, loss_terms, n_iters=20, seed=0):
    import torch
    started = time.monotonic()
    gen = torch.Generator().manual_seed(seed)
    v = [torch.randn(p.shape, generator=gen, dtype=torch.float32).to(device=p.device, dtype=p.dtype) for p in params]
    norm = math.sqrt(_dot(v, v))
    v = [x / norm for x in v]
    rayleigh, residuals = [], []
    for _ in range(n_iters):
        w = hvp(params, loss_terms, v)
        lam = _dot(v, w)
        res = math.sqrt(sum(float((x - lam * y).pow(2).sum(dtype=torch.float64)) for x, y in zip(w, v)))
        rayleigh.append(lam)
        residuals.append(res / abs(lam) if lam else float("inf"))
        norm = math.sqrt(_dot(w, w))
        if norm == 0.0:
            break
        v = [x / norm for x in w]
        del w
    last = rayleigh[-1]
    change = abs(last - rayleigh[-2]) / abs(last) if len(rayleigh) > 1 and last else float("nan")
    return {"definition": "power iteration on exact HVPs; estimate = last Rayleigh quotient v^T H v, ||v|| = 1",
            "estimate": last, "n_iters": n_iters, "seed": seed, "rayleigh": rayleigh, "residuals": residuals,
            "rel_change_last": change, "residual_last": residuals[-1], "seconds": time.monotonic() - started}
```

**`analysis/measure/curvature.py` — `hutchinson_trace_adaptive` (line 194; [on GitHub](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/measure/curvature.py#L194))**

```python
def hutchinson_trace_adaptive(params, loss_terms, min_probes=64, max_probes=512, rel_se=0.03, seed=0, names=None):
    """R10: Rademacher probes (the same generator and order as ``hutchinson_trace``, so its first n probe values are
    those of a fixed n-probe run) until stderr / |mean| < ``rel_se`` with at least ``min_probes``, or ``max_probes``.
    Returns ``hutchinson_trace``'s keys plus ``stop`` ("converged" | "max_probes") and ``rel_stderr``."""
    import torch
    started = time.monotonic()
    gen = torch.Generator().manual_seed(seed)
    names = names or [f"param{i}" for i in range(len(params))]
    values, blocks = [], [0.0] * len(params)
    stop, rel = "max_probes", float("nan")
    while len(values) < max_probes:
        v = rademacher(params, gen)
        hv = hvp(params, loss_terms, v)
        per = [float((a * b).sum(dtype=torch.float64)) for a, b in zip(v, hv)]
        values.append(sum(per))
        blocks = [s + x for s, x in zip(blocks, per)]
        del v, hv
        n = len(values)
        if n >= max(min_probes, 2):
            mean = sum(values) / n
            sd = math.sqrt(sum((x - mean) ** 2 for x in values) / (n - 1))
            rel = (sd / math.sqrt(n)) / abs(mean) if mean else float("inf")
            if rel < rel_se:
                stop = "converged"
                break
    n = len(values)
    mean = sum(values) / n
    std = math.sqrt(sum((x - mean) ** 2 for x in values) / (n - 1)) if n > 1 else float("nan")
    n_params = sum(p.numel() for p in params)
    return {"definition": "Hutchinson tr(H), Rademacher probes until stderr/|mean| < rel_se (min, max probes; R10)",
            "estimate": mean, "std": std, "stderr": std / math.sqrt(n), "n_probes": n, "seed": seed, "probes": values,
            "n_params": n_params, "trace_per_param": mean / n_params,
            "block_traces": {nm: s / n for nm, s in zip(names, blocks)}, "seconds": time.monotonic() - started,
            "stop": stop, "rel_stderr": (std / math.sqrt(n)) / abs(mean) if mean else float("inf"),
            "min_probes": min_probes, "max_probes": max_probes, "rel_se_target": rel_se}
```

**`analysis/measure/curvature.py` — `directional_curvature` (line 231; [on GitHub](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/measure/curvature.py#L231))**

```python
def directional_curvature(params, loss_terms, direction):
    """c(d) = d^T H d / ||d||^2 by one exact HVP (fp32), with ||d|| and ||H d|| (R10)."""
    import torch
    started = time.monotonic()
    norm2 = _dot(direction, direction)
    if norm2 == 0.0:
        raise ValueError("zero direction")
    hd = hvp(params, loss_terms, direction)
    quad = _dot(direction, hd)
    hd_norm = math.sqrt(sum(float(x.double().pow(2).sum()) for x in hd))
    del hd
    torch.cuda.empty_cache() if torch.cuda.is_available() else None
    return {"c": quad / norm2, "dHd": quad, "norm": math.sqrt(norm2), "Hd_norm": hd_norm,
            "seconds": time.monotonic() - started}
```

## θ₀ and c(u) measurement (`tools/p16_curv.py`)

**`tools/p16_curv.py` — `Theta0` (line 87; [on GitHub](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/tools/p16_curv.py#L87))**

```python
class Theta0:
    """θ₀ on the GPU with its loss set, parameters and tokenizer; gradients of the SFT and RL batches."""

    def __init__(self, spec, seed, micro=4, device="cuda"):
        import torch
        from analysis.measure import common
        from rl import problems as P
        from rl.policy import load_policy, state_sha256
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        self.spec, self.seed, self.device, self.micro = spec, seed, device, micro
        self.track = track_of(spec)
        self.path = weights(spec, seed)
        self.model, self.tok, self.eos, self.pad = load_policy(str(self.path), device=device)
        self.model.eval()
        self.sha = state_sha256(self.model)
        self.names, self.params = common.params_of(self.model)
        self.n_params = sum(p.numel() for p in self.params)
        from analysis.measure import curvature
        curvature.assert_no_hub_kernels(self.model)
        vocab = self.model.config.vocab_size
        self.L32 = common.val_loss_set(common.find_dir(str(fwe_dir(self.track))), 2, 16, 1024, vocab, common.VAL_SEED,
                                       name="val_fwe")
        self.terms = common.loss_terms(self.model, self.L32, device, micro)
        self.hvp_check = curvature.checked(self.model, self.params, self.terms)
        self.loss = common.mean_loss(self.model, self.L32, device, micro)
        self.task_cfg = P.load_task_config(str(TC_S if self.track == "S" else TC_N))
        self.tasks, self.marker = self.task_cfg["tasks"], P.marker_of(self.task_cfg)
        self.evalset = P.eval_problems(self.tasks, 512, 0)
        self.prompter = P.Prompter(self.tasks, self.task_cfg.get("few_shot", 0), self.task_cfg.get("few_shot_seed", 0),
                                   "\n\n", exclude={p["question"] for p in self.evalset})

    @classmethod
    def for_test(cls, model, tok, loss_set, task_cfg, device="cpu", micro=2):
        """CPU tests: a tiny model, a stub tokenizer and a small loss set instead of the fetched θ₀ and L32."""
        from analysis.measure import common
        from rl import problems as P
        self = cls.__new__(cls)
        self.spec, self.seed, self.device, self.micro, self.track = "test", 0, device, micro, "N"
        self.model, self.tok = model, tok
        self.eos = self.pad = tok.eos_token_id
        self.model.eval()
        self.names, self.params = common.params_of(model)
        self.n_params = sum(p.numel() for p in self.params)
        self.L32 = loss_set
        self.terms = common.loss_terms(model, loss_set, device, micro)
        from analysis.measure import curvature
        self.hvp_check = curvature.checked(model, self.params, self.terms)
        self.task_cfg = task_cfg
        self.tasks, self.marker = task_cfg["tasks"], P.marker_of(task_cfg)
        self.evalset = P.eval_problems(self.tasks, 8, 0)
        self.prompter = P.Prompter(self.tasks, 0, 0, "\n\n", exclude={p["question"] for p in self.evalset})
        self.max_new = 24
        return self

    def _grads(self):
        g = [p.grad.detach().clone() if p.grad is not None else None for p in self.params]
        g = [x if x is not None else __import__("torch").zeros_like(p) for x, p in zip(g, self.params)]
        for p in self.model.parameters():
            p.grad = None
        return g

    def grad_sft(self, s, n=64):
        from sft.sft import gold_examples, sft_loss
        for p in self.model.parameters():
            p.grad = None
        ex = gold_examples(self.tasks, n, s, 1, self.marker, self.tok, self.eos, self.prompter.shot_questions())
        loss, tokens = sft_loss(self.model, ex, self.pad, False, 16, None)
        return self._grads(), {"batch": n, "loss": loss, "tokens": tokens}

    def grad_rl(self, s, n=64, group=8, max_new=None):
        import torch
        from rl import grpo, problems as P
        from rl.generation import HFGenerator, seed_of
        from rl.policy import completion_logprobs, encode
        max_new = max_new or getattr(self, "max_new", 256)
        batch = P.rl_batch(self.tasks, n, s, 1, self.prompter.shot_questions())
        prompts = [encode(self.tok, self.prompter.prompt(p)) for p in batch]
        gen = getattr(self, "generator", None) or HFGenerator(self.model, self.eos, self.pad, 128, self.device.startswith("cuda"))
        with torch.no_grad():
            comps = gen.generate(prompts, group, 1.0, max_new, seed_of(s, "rollout", 1))
        texts = [[self.tok.decode(c, skip_special_tokens=True) for c in row] for row in comps]
        rewards = [[grpo.REWARD_FN(t, p["answer"], self.marker) for t in row] for row, p in zip(texts, batch)]
        adv = grpo.group_advantages(rewards)
        seqs = [(prompts[i], comps[i][j], adv[i][j]) for i in range(len(prompts)) for j in range(group)]
        normaliser = n * group * max_new
        for p in self.model.parameters():
            p.grad = None
        self.model.train()
        for k in range(0, len(seqs), 16):
            chunk = [x for x in seqs[k:k + 16] if x[2] != 0.0 and len(x[1])]
            if not chunk:
                continue
            ps, cs = [x[0] for x in chunk], [x[1] for x in chunk]
            lengths = torch.tensor([len(c) for c in cs], device=self.device)
            a = torch.repeat_interleave(torch.tensor([x[2] for x in chunk], device=self.device), lengths)
            logp, _ = completion_logprobs(self.model, ps, cs, self.pad, False)
            loss, _ = grpo.policy_loss(logp, logp.detach(), a, normaliser, 0.2)
            loss.backward()
        self.model.eval()
        nonzero = sum(len(set(r)) > 1 for r in rewards) / len(rewards)
        flat = [r for row in rewards for r in row]
        return self._grads(), {"batch": n, "group": group, "nonzero_adv_group_frac": nonzero,
                               "reward_mean": sum(flat) / len(flat),
                               "correct_frac": sum(r == 1.0 for r in flat) / len(flat)}

    def free(self):
        import torch
        del self.model, self.params, self.terms
        gc.collect()
        torch.cuda.empty_cache()
```

**`tools/p16_curv.py` — `c_of` (line 200; [on GitHub](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/tools/p16_curv.py#L200))**

```python
def c_of(t0, kind, s, n):
    from analysis.measure import curvature
    g, info = (t0.grad_sft if kind == "sft" else t0.grad_rl)(s, n)
    r = curvature.directional_curvature(t0.params, t0.terms, g)
    del g
    return {**r, **info, "seed": s}
```

## Predictor fits (analysis/phase16/predictor.py)

**`analysis/phase16/predictor.py` — `spearman` (line 67; [on GitHub](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/phase16/predictor.py#L67))**

```python
def spearman(xs, ys):
    return pearson(ranks(xs), ranks(ys)) if len(xs) >= 3 else float("nan")
```

**`analysis/phase16/predictor.py` — `loglog` (line 71; [on GitHub](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/phase16/predictor.py#L71))**

```python
def loglog(xs, ys):
    """OLS of log y on log x over the points with x > 0 and y > 0: slope, intercept, R², n, excluded count."""
    pts = [(math.log(x), math.log(y)) for x, y in zip(xs, ys) if x is not None and y is not None and x > 0 and y > 0]
    excluded = len(xs) - len(pts)
    if len(pts) < 3:
        return {"n": len(pts), "excluded": excluded}
    lx, ly = [p[0] for p in pts], [p[1] for p in pts]
    mx, my = statistics.fmean(lx), statistics.fmean(ly)
    sxx = sum((x - mx) ** 2 for x in lx)
    slope = sum((x - mx) * (y - my) for x, y in zip(lx, ly)) / sxx
    icpt = my - slope * mx
    ss_res = sum((y - (icpt + slope * x)) ** 2 for x, y in zip(lx, ly))
    ss_tot = sum((y - my) ** 2 for y in ly)
    return {"n": len(pts), "excluded": excluded, "slope": slope, "intercept": icpt,
            "r2": 1 - ss_res / ss_tot if ss_tot else float("nan")}
```

**`analysis/phase16/predictor.py` — `kl_from_passk` (line 117; [on GitHub](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/phase16/predictor.py#L117))**

```python
def kl_from_passk(path):
    try:
        return json.loads(Path(path).read_text())["kl"]["kl_exact"]
    except (OSError, KeyError, json.JSONDecodeError, TypeError):
        return None
```

**`analysis/phase16/predictor.py` — `loss_delta` (line 124; [on GitHub](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/phase16/predictor.py#L124))**

```python
def loss_delta(path, key="val_fwe"):
    try:
        d = json.loads(Path(path).read_text())
        return d["models"]["post"]["losses"][key] - d["models"]["pre"]["losses"][key]
    except (OSError, KeyError, json.JSONDecodeError, TypeError):
        return None
```

**`analysis/phase16/predictor.py` — `sft_points` (line 140; [on GitHub](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/phase16/predictor.py#L140))**

```python
def sft_points():
    pts = []
    dirs = [d for wave in ("w2", "w2x", "w2y") for d in sorted((RES15 / wave).glob("p15-*"))]
    dirs += [d for d in sorted((RES16 / "sft").glob("p16-sft-n-s[345]-[AD]-*"))]  # P1.0's new runs only
    for d in dirs:
        done = d / "DONE"
        if not (done.exists() and done.read_text().strip() == "0") or "smoke" in d.name:
            continue
        ev = read_jsonl(d / "run/eval.jsonl")
        if not ev or ev[-1]["step"] != 300 or "loss_val_fwe" not in ev[0]:
            continue
        seed, arm, lr = parse(d.name)
        pts.append({"run": d.name, "alg": "SFT", "seed": seed, "arm": arm, "lr": lr,
                    "dfwe": ev[-1]["loss_val_fwe"] - ev[0]["loss_val_fwe"], "norm": ev[-1]["update_norm"],
                    "kl": ev[-1].get("kl_exact"), "source": str(d.relative_to(ROOT))})
    return pts
```

**`analysis/phase16/predictor.py` — `rl_points` (line 158; [on GitHub](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/phase16/predictor.py#L158))**

```python
def rl_points():
    pts = []
    w1 = json.loads((RES15 / "w1/w1_table.json").read_text())["runs"]
    for r in w1:
        if r["track"] != "N" or r["set"] not in ("n",) or r.get("d_val_fwe") is None:
            continue
        name = r["run"]
        dirs = list(ROOT.glob(f"results/stage4/*/{name}")) + list(RES15.glob(f"*/{name}"))
        pts.append({"run": name, "alg": "RL k=1", "seed": r["seed"], "arm": r["arm"], "lr": r["lr"],
                    "dfwe": r["d_val_fwe"], "norm": step_norm(dirs), "kl": r.get("kl_exact"), "source": "w1_table"})
    files = {}  # run -> its measured loss.json (a finished W1b/W1c measurement wins over an unfinished on-run one)
    for f in sorted(list(RES15.glob("w5/*/loss.json")) + list(RES16.glob("k/*/loss.json")) + list(RES15.glob("w6m/*/loss.json"))
                    + list(RES15.glob("w3a/*/loss.json")) + list(RES15.glob("w1b/*/*/loss.json"))
                    + list(RES15.glob("w1c/*/*/loss.json")) + list(RES16.glob("fm/*/*/loss.json"))):
        if loss_delta(f) is not None:
            files[f.parent.name] = f
    for name, f in sorted(files.items()):
        p = parse(name)
        if p is None or name in {q["run"] for q in pts}:
            continue
        seed, arm, lr = p
        k = re.search(r"-k(\d+)", name)
        dirs = [d for d in list(RES15.glob(f"*/{name}")) + list(RES16.glob(f"*/{name}"))
                + list(ROOT.glob(f"results/stage4/*/{name}")) if (d / "steps.jsonl").exists()]
        kl = kl_from_passk(f.parent / "passk/passk_after.json")
        for g in RES16.glob(f"fm/*/{name}/passk/passk_after.json"):
            kl = kl_from_passk(g)
        pts.append({"run": name, "alg": "RL k>1" if k else "RL k=1", "k": int(k.group(1)) if k else 1,
                    "negzero": "negzero" in name, "seed": seed, "arm": arm, "lr": lr, "dfwe": loss_delta(f),
                    "norm": step_norm(dirs), "kl": kl, "source": str(f.relative_to(ROOT))})
    return [p for p in pts if p["dfwe"] is not None and p["norm"] is not None]
```

**`analysis/phase16/predictor.py` — `fits` (line 204; [on GitHub](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/phase16/predictor.py#L204))**

```python
def fits(points):
    out = {}
    groups = {"SFT": [p for p in points if p["alg"] == "SFT"], "RL k=1": [p for p in points if p["alg"] == "RL k=1"],
              "RL k>1": [p for p in points if p["alg"] == "RL k>1"], "pooled": points}
    for g, pts in groups.items():
        out[g] = {"n": len(pts)}
        for x in ("P", "Q_tr", "kl", "norm2"):
            have = [p for p in pts if p.get(x) is not None]
            ys = [p["dfwe"] for p in have]
            xs = [p[x] for p in have]
            out[g][x] = {"n": len(have), "spearman": spearman(xs, ys), "loglog": loglog(xs, ys),
                         "excluded_runs": [p["run"] for p in have if not (p[x] > 0 and p["dfwe"] > 0)]}
    return out
```

## Off-policy tables and sign test (analysis/phase16/offpolicy.py)

**`analysis/phase16/offpolicy.py` — `measured` (line 37; [on GitHub](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/phase16/offpolicy.py#L37))**

```python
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
```

**`analysis/phase16/offpolicy.py` — `sft_matched` (line 83; [on GitHub](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/phase16/offpolicy.py#L83))**

```python
def sft_matched(seed, arm, norm):
    """Δ val_fwe of the same arm and seed's SFT at the k-run's ‖Δθ‖ (lowest LR whose step-300 norm reaches it)."""
    for lr in SFT_LRS:
        rows, src = R.sft_rows(seed, arm, lr)
        if rows is None:
            continue
        if rows[-1]["update_norm"] >= norm:
            return R.interp_at(rows, "update_norm", norm), f"{src} (SFT {lr})"
    return None, "beyond the SFT range"
```

**`analysis/phase16/offpolicy.py` — `sign_p` (line 94; [on GitHub](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/phase16/offpolicy.py#L94))**

```python
def sign_p(k, n):
    """One-sided sign test P(X >= k), X ~ Bin(n, 1/2)."""
    return sum(math.comb(n, i) for i in range(k, n + 1)) / 2 ** n
```

**`analysis/phase16/offpolicy.py` — `main` (line 99; [on GitHub](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/phase16/offpolicy.py#L99))**

```python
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
```

## R11 (analysis/phase16/decide16.py)

**`analysis/phase16/decide16.py` — `r11` (line 62; [on GitHub](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/phase16/decide16.py#L62))**

```python
def r11(run_dir, last=(251, 300)):
    steps = read_jsonl(Path(run_dir) / "steps.jsonl")
    ev = {int(r["step"]): r["pass1"] for r in read_jsonl(Path(run_dir) / "eval.jsonl")}
    window = [r["entropy"] for r in steps if last[0] <= r["step"] <= last[1] and r.get("entropy") is not None]
    ent = statistics.fmean(window) if window else None
    bad = [r["step"] for r in steps if r.get("loss") is None or r.get("grad_norm") is None
           or not math.isfinite(r["loss"]) or not math.isfinite(r["grad_norm"]) or (r.get("skipped") or 0) > 0]
    p0, p300 = ev.get(0), ev.get(last[1])
    low_entropy = ent is not None and ent < 0.005
    dropped = p0 is not None and p300 is not None and p300 < p0 - 0.10
    collapsed = (low_entropy and dropped) or bool(bad)
    return {"run": Path(run_dir).name, "entropy_mean_251_300": ent, "pass1_step0": p0, "pass1_step300": p300,
            "clause_entropy_below_0.005": low_entropy, "clause_pass1_drop_over_0.10": dropped,
            "nonfinite_or_skipped_steps": bad[:20], "n_nonfinite_or_skipped": len(bad), "collapsed": collapsed}
```

**`analysis/phase16/decide16.py` — `k16_jobs` (line 78; [on GitHub](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/phase16/decide16.py#L78))**

```python
def k16_jobs(arm):
    from tools.p16_make_jobs import SMOKE12, TC, init_of
    return [{"name": f"rl-p16-k-n-s{s}-{arm}-lr3e-5-k16", "wave": "k", "part": 1, "init": init_of(s, arm), "lr": 3e-5,
             "task_config": TC, "gpu": None, "args": ["--set", "updates_per_batch=16"], "post_measure": True,
             "after": [SMOKE12]} for s in (0, 1, 2)]
```

**`analysis/phase16/decide16.py` — `main` (line 85; [on GitHub](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/phase16/decide16.py#L85))**

```python
def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--dry_run", action="store_true")
    args = p.parse_args(argv)
    out = {"r11": [], "k16": None}
    for d in sorted((RES / "k").glob("rl-p16-k-*")):
        if not finished(d):
            continue
        r = r11(d)
        out["r11"].append(r)
        if not args.dry_run and not logged("R11", r["run"]):
            log("R11", {"run": r["run"], "rule": "entropy mean 251-300 < 0.005 and pass1(300) < pass1(0) - 0.10, "
                        "or a non-finite/skipped step"}, "collapsed" if r["collapsed"] else "healthy", [r["run"]], r)
    k8 = {a: [RES / "k" / f"rl-p16-k-n-s{s}-{a}-lr3e-5-k8" for s in (0, 1, 2)] for a in ("A", "B")}
    if all(finished(d) for ds in k8.values() for d in ds) and not logged("R11-k16"):
        decision, added = {}, []
        for arm, ds in k8.items():
            n = sum(r11(d)["collapsed"] for d in ds)
            decision[arm] = {"k8_collapsed_seeds": n, "outcome": "add k = 16" if n <= 1 else "breaks at k = 8"}
            if n <= 1:
                added += k16_jobs(arm)
        out["k16"] = decision
        if not args.dry_run:
            if added:
                (JOBS / "23_p12b_k16.json").write_text(json.dumps(added, indent=1) + "\n")
            log("R11-k16", {"k8_runs": [d.name for ds in k8.values() for d in ds]}, json.dumps(decision),
                [j["name"] for j in added], decision)
    print(json.dumps(out, indent=1))
    return out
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

## Probe and quantisation

**`tools/p16_probe.py` — `random_dirs` (line 31; [on GitHub](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/tools/p16_probe.py#L31))**

```python
def random_dirs(shapes, seed, norm):
    """N_RANDOM Gaussian directions (CPU generators 4242 + 100 seed + i), each scaled to ``norm``."""
    import torch
    out = []
    for i in range(N_RANDOM):
        g = torch.Generator().manual_seed(4242 + 100 * seed + i)
        r = [torch.randn(s, generator=g) for s in shapes]
        n = math.sqrt(sum(float(x.double().pow(2).sum()) for x in r))
        out.append([x * (norm / n) for x in r])
    return out
```

**`tools/p16_probe.py` — `main` (line 43; [on GitHub](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/tools/p16_probe.py#L43))**

```python
def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--plan", required=True)
    p.add_argument("--seeds", type=int, nargs="+", required=True)
    p.add_argument("--micro", type=int, default=8)
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)
    import torch
    from analysis.measure import common
    from rl.policy import state_sha256
    from train.load import load_model
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    plan = json.loads((ROOT / args.plan).read_text())
    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    work = Path.home() / "p16work/probe" / out.name
    dev = "cuda"
    for seed in args.seeds:
        dest = out / f"probe-s{seed}.json"
        rec = json.loads(dest.read_text()) if dest.exists() else {}
        if rec.get("finished"):
            continue
        sp = plan["seeds"][str(seed)]
        arms = sp["arms"]
        theta0, sha0, names = {}, {}, None
        scratch = None
        for arm in arms:
            path = weights(sp["theta0"][arm], seed)
            m, _ = load_model(str(path), device=dev, dtype=torch.float32)
            nm = [n for n, _ in m.named_parameters()]
            names = names or nm
            if nm != names:
                raise SystemExit("parameter names differ between arms")
            theta0[arm] = [q.detach().clone() for _, q in m.named_parameters()]
            sha0[arm] = state_sha256(m)
            if scratch is None:
                scratch = m
            else:
                del m
        params = [q for _, q in scratch.named_parameters()]
        L = common.val_loss_set(common.find_dir(str(fwe_dir("N"))), 32, 16, 1024, scratch.config.vocab_size,
                                common.VAL_SEED, name="val_fwe")
        dirs, norms, sources = {}, {}, {}
        logs = out / f"logs-s{seed}"
        logs.mkdir(exist_ok=True)
        for t_name in TYPES:
            for arm in arms:
                run = sp["runs"].get(t_name, {}).get(arm)
                if run is None:
                    continue
                if run.get("init_sha256") == "hub-config":
                    from huggingface_hub import hf_hub_download
                    run = {**run, "init_sha256": json.loads(Path(hf_hub_download(
                        W.HUB, f"runs/{run['name']}/config.json", force_download=True)).read_text())["run"]["init_sha256"]}
                if run.get("init_sha256") and run["init_sha256"] != sha0[arm]:
                    raise SystemExit(f"{run['name']}: init_sha256 {run['init_sha256']} != theta0 {sha0[arm]}")
                final, src, downloaded = W.fetch_final({"name": run["name"], "final_sources": run["final_sources"]},
                                                       work, logs)
                if final is None:
                    raise SystemExit(f"{run['name']}: final not found ({src})")
                m1, _ = load_model(final, device="cpu", dtype=torch.float32)
                p1 = dict(m1.named_parameters())
                d = [(p1[n].detach().float() - b.cpu()).pin_memory() for n, b in zip(names, theta0[arm])]  # CPU
                del m1, p1
                dirs[(t_name, arm)] = d
                norms[f"{t_name}|{arm}"] = math.sqrt(sum(float(x.double().pow(2).sum()) for x in d))
                sources[f"{t_name}|{arm}"] = {"run": run["name"], "source": src,
                                              "sha256": sha256_file(final / "model.safetensors")}
                if downloaded:
                    shutil.rmtree(work, ignore_errors=True)
        rand = {}
        for t_name in TYPES:
            have = [norms[f"{t_name}|{a}"] for a in arms if f"{t_name}|{a}" in norms]
            if have:
                n_t = sum(have) / len(have)
                rand[t_name] = (n_t, [[x.pin_memory() for x in r] for r in random_dirs([b.shape for b in theta0[arms[0]]],
                                                                                         seed, n_t)])  # CPU
        rec.update({"seed": seed, "arms": arms, "theta0_sha256": sha0, "norms": norms, "sources": sources,
                    "random_norm": {k: v[0] for k, v in rand.items()}, "loss_set": L.describe(),
                    "host": os.uname().nodename, "losses": rec.get("losses", {})})

        def loss_at(base, delta, t):
            # directions live in (pinned) CPU memory and are added tensor by tensor: the GPU holds only the bases
            with torch.no_grad():
                for q, b, d in zip(params, base, delta if delta is not None else [None] * len(base)):
                    q.copy_(b)
                    if d is not None:
                        q.add_(d.to(dev, non_blocking=True), alpha=t)
            return common.mean_loss(scratch, L, dev, args.micro)

        started = time.monotonic()
        for x in arms:
            if x in rec.get("done_bases", []):
                continue
            got = {"base": loss_at(theta0[x], None, 0)}
            for (t_name, y), d in dirs.items():
                for t in (1, 2):
                    got[f"{t_name}|{y}|{t}"] = loss_at(theta0[x], d, t)
            for t_name, (_, rs) in rand.items():
                for i, r in enumerate(rs):
                    for t in (1, 2):
                        got[f"rand-{t_name}|{i}|{t}"] = loss_at(theta0[x], r, t)
            rec["losses"][x] = got
            rec.setdefault("done_bases", []).append(x)
            write(dest, rec)
            print(f"seed {seed} base {x}: {len(got)} losses ({time.monotonic() - started:.0f}s)", flush=True)
        rec["finished"] = True
        write(dest, rec)
        del scratch, params, theta0, dirs, rand
        torch.cuda.empty_cache()
    return 0
```

**`tools/p16_quant.py` — `main` (line 26; [on GitHub](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/tools/p16_quant.py#L26))**

```python
def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--models", nargs="+", required=True, metavar="LABEL=FILE@SEED")
    p.add_argument("--vllm_mem", default="0.08")
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)
    import torch
    from analysis.phase16 import quant
    from rl.policy import load_policy, state_sha256
    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    status = 0
    for item in args.models:
        label, _, rest = item.partition("=")
        spec, _, seed = rest.rpartition("@")
        mine = out / label
        if (mine / "quant.json").exists() and json.loads((mine / "quant.json").read_text()).get("ok"):
            print("skip", label, flush=True)
            continue
        logs = mine / "logs"
        logs.mkdir(parents=True, exist_ok=True)
        t = time.time()
        track = track_of(spec)
        path = weights(spec, int(seed))
        model, tok, _, _ = load_policy(str(path), device="cpu")
        model.eval()
        base, q = mine / "base_fp16", mine / "q_int4"
        mb = quant.fp16_copy(model)
        mq, report = quant.quantized_copy(model)
        for m, d in ((mb, base), (mq, q)):
            m.save_pretrained(d, safe_serialization=True)
            tok.save_pretrained(d)
        rec = {"label": label, "spec": spec, "seed": int(seed), "track": track, "fp32_state_sha256": state_sha256(model),
               "base_state_sha256": state_sha256(mb), "q_state_sha256": state_sha256(mq), "report": report,
               "host": os.uname().nodename, "steps": {}}
        del model, mb, mq
        fwe = str(fwe_dir(track))
        tc = str(TC_S if track == "S" else TC_N)
        cmd = [sys.executable, "-m", "analysis.measure.run", "--models", f"base={base}", f"q={q}", "--measures", "loss",
               "--loss_sets", "val_fwe", "--fwe_dir", fwe, "--seq", "1024", "--micro_batch", "4", "--batch_size", "16"]
        rec["steps"]["loss512"] = W.run(cmd + ["--batches", "32", "--out", str(mine / "loss.json")], logs / "loss.log")
        rec["steps"]["loss32"] = W.run(cmd + ["--batches", "2", "--out", str(mine / "loss32.json")], logs / "loss32.log")
        for tag, d in (("base", base), ("q", q)):
            pk = [sys.executable, "-m", "rl.passk_after", "--model", str(d), "--task-config", tc, "--backend", "vllm",
                  "--out", str(mine / f"passk-{tag}"), "--n", "8", "--set", f"vllm_gpu_memory_utilization={args.vllm_mem}"]
            rec["steps"][f"passk_{tag}"] = W.run(pk, logs / f"passk-{tag}.log")
        rec["ok"] = all(code == 0 for code, _ in rec["steps"].values())
        rec["seconds"] = time.time() - t
        status = status or (0 if rec["ok"] else 1)
        (mine / "quant.json").write_text(json.dumps(rec, indent=1) + "\n")
        shutil.rmtree(base, ignore_errors=True)
        shutil.rmtree(q, ignore_errors=True)
        torch.cuda.empty_cache()
        print("done", label, rec["steps"], flush=True)
    return status
```

## RL advantages incl. `advantage_clip_min` (rl/grpo.py)

**`rl/grpo.py` — `group_advantages` (line 172; [on GitHub](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/rl/grpo.py#L172))**

```python
def group_advantages(rewards):
    """Dr. GRPO advantages: reward minus its group's mean, no std normalisation."""
    return [[r - sum(row) / len(row) for r in row] for row in rewards]
```

**`rl/grpo.py` — `clip_advantages` (line 177; [on GitHub](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/rl/grpo.py#L177))**

```python
def clip_advantages(advantages, floor):
    """Phase 1.6 P1.2: max(A, floor) per rollout (floor 0.0 zeroes the negative advantages); None returns the input."""
    if floor is None:
        return advantages
    return [[a if a >= floor else floor for a in row] for row in advantages]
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

## Part 2 readiness tool (`tools/p16_p2.py`)

**`tools/p16_p2.py` — `smoke` (line 264; [on GitHub](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/tools/p16_p2.py#L264))**

```python
def smoke(args):
    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    scratch = nvme() / f"p2-{args.size}"
    hf = ensure_converted(args.size, out)
    from tools.p15_sft_job import track_s_data
    val_mix, val_fwe = track_s_data(Path.home() / "p15data/data/S")
    gsm = getattr(args, "gsm", False)  # PREREG A37: GSM8K-style placeholder prompts (4-shot), eval on 64 problems
    tc = "configs/phase16/task_config_p2_gsm8k.json" if gsm else "configs/stage4/task_config_track_s.json"
    rec = {"size": args.size, "host": os.uname().nodename, "task_config": tc, "items": {}}
    name = "smoke_gsm.json" if gsm else "smoke.json"
    import shutil  # a retried smoke measures again: an old finished run folder would make rl.grpo/sft.sft exit at once
    for d in [*scratch.glob("gsm-grpo-*" if gsm else "grpo-*"), scratch / ("gsm-sft" if gsm else "sft")]:
        shutil.rmtree(d, ignore_errors=True)

    def save():
        (out / name).write_text(json.dumps(rec, indent=1, default=str) + "\n")

    ladder = [{}, {"vllm_gpu_memory_utilization": 0.20}, {"micro_batch": 4}, {"gen_batch": 64}]
    base = {"steps": 10, "eval_every": 10, "sync_check_every": 5, "vllm_gpu_memory_utilization": 0.30, "micro_batch": 8,
            "gen_batch": 128}
    if gsm:
        base.update(eval_problems=64, few_shot=4)
    grpo = None
    for i, step in enumerate(ladder):
        cfg = {**base, **{k: v for s in ladder[:i + 1] for k, v in s.items()}}
        d = scratch / (f"gsm-grpo-{i}" if gsm else f"grpo-{i}")
        cmd = [sys.executable, "-m", "rl.grpo", "--init", str(hf), "--task-config", tc, "--lr", "1e-6", "--backend",
               "vllm", "--out", str(d), "--set", *[f"{k}={v}" for k, v in cfg.items()]]
        r = run(cmd, out / (f"gsm-grpo-{i}.log" if gsm else f"grpo-{i}.log"))
        rows = summary_rows(d / "steps.jsonl")
        r.update(ladder_step=i, config=cfg, rows=[{k: x.get(k) for k in ("step", "reward_mean", "gen_s", "train_s",
                                                                        "sync_s", "step_s", "mem_alloc_gb", "mem_used_gb",
                                                                        "sync_err", "loss", "grad_norm", "skipped")}
                                                  for x in rows])
        rec["items"][f"grpo_vllm_ladder{i}"] = r
        save()
        if not r["oom"]:
            grpo = (d, cfg, rows)
            break
    if grpo:
        d, cfg, rows = grpo
        cmd = [sys.executable, "-m", "rl.grpo", "--init", str(hf), "--task-config", tc, "--lr", "1e-6", "--backend", "hf",
               "--out", str(scratch / ("gsm-grpo-hf" if gsm else "grpo-hf")), "--set", *[f"{k}={v}" for k, v in cfg.items()
                                                             if k not in ("vllm_gpu_memory_utilization",)]]
        r = run(cmd, out / ("gsm-grpo-hf.log" if gsm else "grpo-hf.log"))
        hrows = summary_rows(scratch / ("gsm-grpo-hf" if gsm else "grpo-hf") / "steps.jsonl")
        r["rows"] = [{k: x.get(k) for k in ("step", "reward_mean", "gen_s", "train_s", "step_s")} for x in hrows]
        rec["items"]["grpo_hf_reference"] = r
        import statistics
        if len(rows) == 10 and len(hrows) == 10:
            mv, mh = statistics.fmean(x["reward_mean"] for x in rows), statistics.fmean(x["reward_mean"] for x in hrows)
            sv, sh = statistics.stdev(x["reward_mean"] for x in rows), statistics.stdev(x["reward_mean"] for x in hrows)
            bound = 2 * (sv ** 2 / 10 + sh ** 2 / 10) ** 0.5
            vrows = rec["items"][[k for k in rec["items"] if k.startswith("grpo_vllm")][-1]]
            nonfinite = any(x.get("loss") is None or x.get("grad_norm") is None or (x.get("skipped") or 0) > 0 for x in rows)
            sync = [x["sync_err"] for x in rows if x.get("sync_err") is not None]
            rec["r12"] = {"no_oom": True, "peak_mib": vrows["peak_mib"], "peak_le_76GB": vrows["peak_mib"] <= 76 * 1024,
                          "sync_err_max": max(sync) if sync else None,
                          "sync_err_le_0.002": bool(sync) and max(sync) <= 0.002, "no_nonfinite": not nonfinite,
                          "reward_mean_vllm": mv, "reward_mean_hf": mh, "noise_bound": bound,
                          "rewards_match": abs(mv - mh) < bound}
            rec["r12"]["pass"] = all(rec["r12"][k] for k in ("no_oom", "peak_le_76GB", "sync_err_le_0.002",
                                                             "no_nonfinite", "rewards_match"))
        save()
    else:
        rec["r12"] = {"pass": False, "reason": "OOM after ladder steps 1-3 (step 4, a CPU reference copy, is not "
                                                 "implemented in rl.grpo): stopped, as R12 says"}
        save()
    sd = scratch / ("gsm-sft" if gsm else "sft")
    cmd = [sys.executable, "-m", "sft.sft", "--init", str(hf), "--task-config", tc, "--lr", "1e-5", "--backend", "vllm",
           "--out", str(sd), "--set", "steps=10", "eval_every=10", f"val_mix_dir={val_mix}",
           f"val_fwe_dir={val_fwe}", "vllm_gpu_memory_utilization=0.30", *(["eval_problems=64", "few_shot=4"] if gsm else [])]
    r = run(cmd, out / ("gsm-sft.log" if gsm else "sft.log"))
    r["rows"] = [{k: x.get(k) for k in ("step", "loss", "step_s")} for x in summary_rows(sd / "steps.jsonl")]
    r["eval"] = [{k: x.get(k) for k in ("step", "eval_s", "pass1", "loss_val_fwe")} for x in
                 summary_rows(sd / "eval.jsonl")]
    rec["items"]["sft"] = r
    save()
    if gsm:
        return 0
    cmd = [sys.executable, str(ROOT / "tools/p16_p2.py"), "curv", "--hf", str(hf), "--out", str(out / "curv.json")]
    rec["items"]["curvature"] = run(cmd, out / "curv.log")
    if (out / "curv.json").exists():
        rec["items"]["curvature"]["result"] = json.loads((out / "curv.json").read_text())
    save()
    rec["items"]["lm_eval"] = lm_eval(hf, scratch, out)
    save()
    return 0
```

**`tools/p16_p2.py` — `curv` (line 386; [on GitHub](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/tools/p16_p2.py#L386))**

```python
def curv(args):
    """One 16-probe Hutchinson trace and one directional HVP (SFT gradient, batch 64, seed 0) on L32 of Track S."""
    os.environ["USE_HUB_KERNELS"] = "0"  # PREREG A38: hub kernels break double backprop
    import torch
    from analysis.measure import curvature
    from tools.p16_curv import Theta0
    t0 = Theta0.__new__(Theta0)
    from analysis.measure import common
    from rl import problems as P
    from rl.policy import load_policy
    t0.spec, t0.seed, t0.device, t0.micro, t0.track = str(args.hf), 0, "cuda", 2, "S"
    torch.backends.cuda.matmul.allow_tf32 = False
    t0.model, t0.tok, t0.eos, t0.pad = load_policy(str(args.hf), device="cuda")
    t0.model.eval()
    t0.names, t0.params = common.params_of(t0.model)
    # micro-batch 1 above 1B parameters: with hub kernels off, micro 2 needs > 79 GB at 1.7B (OOM 2027-01-01 00:2x)
    t0.micro = 1 if sum(x.numel() for x in t0.params) > 1e9 else 2
    from tools.p16_curv import fwe_dir
    t0.L32 = common.val_loss_set(common.find_dir(str(fwe_dir("S"))), 2, 16, 1024, t0.model.config.vocab_size,
                                 common.VAL_SEED, name="val_fwe")
    t0.terms = common.loss_terms(t0.model, t0.L32, "cuda", t0.micro)
    check = curvature.checked(t0.model, t0.params, t0.terms)
    t0.task_cfg = P.load_task_config(str(ROOT / "configs/stage4/task_config_track_s.json"))
    t0.tasks, t0.marker = t0.task_cfg["tasks"], P.marker_of(t0.task_cfg)
    t0.evalset = P.eval_problems(t0.tasks, 512, 0)
    t0.prompter = P.Prompter(t0.tasks, 0, 0, "\n\n", exclude={p["question"] for p in t0.evalset})
    t = time.time()
    loss = common.mean_loss(t0.model, t0.L32, "cuda", t0.micro)
    loss_s = time.time() - t
    tr = curvature.hutchinson_trace(t0.params, t0.terms, 16, 0)
    g, _ = t0.grad_sft(0)
    c = curvature.directional_curvature(t0.params, t0.terms, g)
    res = {"loss_L32": loss, "loss_seconds": loss_s, "trace16": {k: tr[k] for k in ("estimate", "stderr", "seconds")},
           "seconds_per_hvp": tr["seconds"] / 16, "c_sft": c["c"], "hvp_seconds": c["seconds"],
           "peak_alloc_gb": torch.cuda.max_memory_allocated() / 1e9, "hvp_check": check, "micro_batch": t0.micro}
    Path(args.out).write_text(json.dumps(res, indent=1) + "\n")
    return 0
```

**`tools/p16_p2.py` — `dtype_probe` (line 438; [on GitHub](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/tools/p16_p2.py#L438))**

```python
def dtype_probe(args):
    """PREREG A37 readiness finding, diagnostic only (the fp16 recipe is not changed). Forward passes of the converted
    model in fp32, under fp16 autocast (the recipe's forward) and under bf16 autocast, on (a) 8 x 1024 val_fwe tokens
    (loss) and (b) the 8 first 4-shot GSM8K placeholder prompts (their token lengths): the largest finite |hidden
    state| per decoder layer and MLP, and the count of non-finite hidden states and logits. Writes <out>/dtype.json."""
    os.environ["USE_HUB_KERNELS"] = "0"
    import torch
    from analysis.measure import common
    from rl import problems as P
    from rl.policy import encode, load_policy
    from tools.p16_curv import fwe_dir
    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    hf = ensure_converted(args.size, out)
    model, tok, _, _ = load_policy(str(hf), device="cuda")
    model.eval()
    ls = common.val_loss_set(common.find_dir(str(fwe_dir("S"))), 1, 8, 1024, model.config.vocab_size,
                             common.VAL_SEED, name="val_fwe")
    cfg = P.load_task_config(str(ROOT / "configs/phase16/task_config_p2_gsm8k.json"))
    ev = P.eval_problems(cfg["tasks"], 8, 0)
    pr = P.Prompter(cfg["tasks"], cfg["few_shot"], cfg["few_shot_seed"], "\n\n", exclude={p["question"] for p in ev})
    gsm = [encode(tok, pr.prompt(p)) for p in ev]
    rec = {"size": args.size, "host": os.uname().nodename, "fp16_max": float(torch.finfo(torch.float16).max),
           "loss_set": ls.describe(), "gsm_prompt_tokens": [len(r) for r in gsm], "modes": {}}

    def forward_stats(dt, inputs):
        stats = {}

        def hook(name):
            def h(_mod, _inp, outp):
                t = (outp[0] if isinstance(outp, tuple) else outp).detach()
                fin = torch.isfinite(t)
                st = stats.setdefault(name, {"max_abs": 0.0, "nonfinite": 0})
                if fin.any():
                    st["max_abs"] = max(st["max_abs"], float(t[fin].abs().max()))
                st["nonfinite"] += int((~fin).sum())
            return h
        hooks = [m.register_forward_hook(hook(f"layer{i}")) for i, m in enumerate(model.model.layers)]
        hooks += [m.mlp.register_forward_hook(hook(f"layer{i}.mlp")) for i, m in enumerate(model.model.layers)]
        total, bad_logits = 0.0, 0
        try:
            with torch.no_grad(), torch.autocast("cuda", dtype=dt or torch.float16, enabled=dt is not None):
                for ids, targets in inputs:
                    logits = common.forward_logits(model, ids.cuda())
                    bad_logits += int((~torch.isfinite(logits)).sum())
                    if targets is not None:
                        total += float(torch.nn.functional.cross_entropy(
                            logits.reshape(-1, logits.shape[-1]), targets.cuda().reshape(-1), ignore_index=-100,
                            reduction="sum").double())
        finally:
            for h in hooks:
                h.remove()
        worst = max(stats.items(), key=lambda kv: kv[1]["max_abs"])
        return {"loss_sum": total, "nonfinite_logits": bad_logits,
                "nonfinite_hidden": sum(v["nonfinite"] for v in stats.values()), "max_abs": worst[1]["max_abs"],
                "max_abs_at": worst[0], "per_module": stats}

    for mode, dt in (("fp32", None), ("fp16_autocast", torch.float16), ("bf16_autocast", torch.bfloat16)):
        a = forward_stats(dt, list(common.micro_batches(ls, 1)))
        a["loss"] = a.pop("loss_sum") / ls.n_targets
        g = forward_stats(dt, [(torch.tensor([r]), None) for r in gsm])
        g.pop("loss_sum")
        rec["modes"][mode] = {"val_fwe": a, "gsm_prompts": g}
        log(f"{args.size} {mode}: val_fwe loss {a['loss']:.4f}, non-finite logits {a['nonfinite_logits']}, max |h| "
            f"{a['max_abs']:.4g} at {a['max_abs_at']}; gsm prompts non-finite logits {g['nonfinite_logits']}, "
            f"max |h| {g['max_abs']:.4g} at {g['max_abs_at']}")
    (out / "dtype.json").write_text(json.dumps(rec, indent=1) + "\n")
    return 0
```

**`tools/p16_p2.py` — `train_rate` (line 508; [on GitHub](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/tools/p16_p2.py#L508))**

```python
def train_rate(args):
    """P2.3 input, diagnostic only (no run is trained): tokens/s of a training step at SmolLM2's sequence length (2048,
    the branches' batch) with the recipe's numerics (fp32 master weights, fp16 autocast + GradScaler, AdamW, grad clip
    1.0) at the largest micro-batch of 8, 4, 2, 1 that fits on the GPU; 12 steps on val_fwe tokens, the rate over steps
    3-12 (synchronised wall time). Writes <out>/trainrate.json."""
    import gc
    import torch
    import torch.nn.functional as F
    from analysis.measure import common
    from tools.p16_curv import fwe_dir
    from train.load import load_model
    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    hf = ensure_converted(args.size, out)
    seq = 2048
    rec = {"size": args.size, "host": os.uname().nodename, "seq": seq, "tries": []}
    def one(micro):
        """One micro-batch size; every tensor is local here, so an OOM frees with the exception (a first version kept
        the failed step's graph referenced and made every smaller size OOM too)."""
        model, _ = load_model(str(hf), device="cuda", dtype=torch.float32)
        model.train()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-5, weight_decay=0.01)
        scaler = torch.amp.GradScaler("cuda")
        ls = common.val_loss_set(common.find_dir(str(fwe_dir("S"))), 12, micro, seq, model.config.vocab_size,
                                 common.VAL_SEED, name="val_fwe")
        times = []
        for ids, targets in ls.batches:
            torch.cuda.synchronize()
            t = time.time()
            with torch.autocast("cuda", dtype=torch.float16):
                logits = model(input_ids=ids.cuda(), use_cache=False).logits
            loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), targets.cuda().reshape(-1),
                                   ignore_index=-100)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            del logits
            torch.cuda.synchronize()
            times.append(time.time() - t)
        steady = times[2:]
        return {"micro": micro, "ok": True, "step_s": sum(steady) / len(steady),
                "tok_s": micro * seq * len(steady) / sum(steady),
                "peak_alloc_gb": torch.cuda.max_memory_allocated() / 1e9, "loss_last": float(loss)}

    for micro in (8, 4, 2, 1):
        torch.cuda.reset_peak_memory_stats()
        try:
            r = one(micro)
        except torch.OutOfMemoryError:
            r = {"micro": micro, "ok": False, "oom": True}
        gc.collect()
        torch.cuda.empty_cache()
        rec["tries"].append(r)
        log(f"{args.size} micro {micro}: " + (f"{r['tok_s']:.0f} tok/s, peak {r['peak_alloc_gb']:.1f} GB" if r["ok"]
                                              else "OOM"))
        if r["ok"]:
            break
    (out / "trainrate.json").write_text(json.dumps(rec, indent=1) + "\n")
    return 0 if any(t["ok"] for t in rec["tries"]) else 1
```

## Cost sheet (analysis/phase16/cost.py)

**`analysis/phase16/cost.py` — `rates` (line 52; [on GitHub](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/phase16/cost.py#L52))**

```python
def rates(size, gsm_tokens):
    """Measured per-item rates of one size (None where the result file is not in yet)."""
    gsm = load(f"p16-p2-gsm-{size}-r2/smoke_gsm.json") or load(f"p16-p2-gsm-{size}/smoke_gsm.json")
    r = {"sources": {}}
    if gsm:
        grpo = [k for k, v in gsm["items"].items() if k.startswith("grpo_vllm") and v.get("rc") == 0]
        if grpo:
            v = gsm["items"][grpo[-1]]
            r["grpo_gen_s"] = mean(x["gen_s"] for x in v["rows"])
            r["grpo_train_s"] = mean(x["train_s"] for x in v["rows"])
            r["grpo_config"] = {k: v["config"][k] for k in ("vllm_gpu_memory_utilization", "micro_batch", "gen_batch")}
            r["grpo_peak_mib"] = v.get("peak_mib")
            r["sources"]["grpo"] = f"{gsm.get('task_config')} smoke, {grpo[-1]}"
        ev = (gsm["items"].get("sft") or {}).get("eval") or []
        if ev:
            r["gsm_eval_s_per_problem"] = ev[0]["eval_s"] / 64
            r["sources"]["gsm_eval"] = "GSM8K smoke, SFT step-0 eval (64 problems, greedy + 8 samples)"
    curv = load(f"p16-p2-recurv-{size}/curv.json")
    if curv:
        r["s_per_hvp"] = curv["seconds_per_hvp"]
        r["l32_s"] = curv["loss_seconds"]
        r["sources"]["hvp"] = f"recurv (hub kernels off, micro-batch {curv.get('micro_batch', 2)})"
    tr = load(f"p16-p2-trainrate-{size}-r2/trainrate.json") or load(f"p16-p2-trainrate-{size}/trainrate.json")
    ok = [t for t in (tr or {}).get("tries", []) if t.get("ok")]
    if ok:
        r["train_tok_s"] = ok[0]["tok_s"]
        r["sources"]["train"] = f"trainrate (seq {tr['seq']}, micro-batch {ok[0]['micro']})" + (
            "; a LOWER BOUND on the rate (larger micro-batches not measured cleanly; the re-measure was dropped at the human's request, so the branch item is an upper bound)"
            if size == "1700M" and not (P2 / f"p16-p2-trainrate-{size}-r2/trainrate.json").exists() else "")
    lm = load(f"../p2-shared/p16-p2-lmeval-{size}/lmeval.json") or load(f"p16-p2-lmeval-{size}/lmeval.json")
    if lm and all(v.get("rc") == 0 for v in lm["lm_eval"].values()):
        r["lmeval_s"] = sum(v["seconds"] for v in lm["lm_eval"].values())
        r["sources"]["lmeval"] = "lm-eval job (mmlu limit 2/subject, hellaswag 200, arc_easy 200)"
    if gsm_tokens and r.get("train_tok_s"):
        r["sft_step_s"] = SFT_EXAMPLES * gsm_tokens / r["train_tok_s"]
    return r
```

**`analysis/phase16/cost.py` — `items` (line 90; [on GitHub](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/phase16/cost.py#L90))**

```python
def items(r):
    """[(item, GPU-hours or None, how)] of the matrix at one size."""
    h = lambda s: s / 3600 if s is not None else None  # noqa: E731
    out = []
    t = r.get("train_tok_s")
    out.append(("branches B and C, 2B tokens each", h(2 * TOKENS_BRANCH / t) if t else None,
                "2 x 2e9 tokens / measured training tok/s"))
    out.append(("D merge", 0.0, "a weight average on CPU"))
    out.append(("geometry (R10) on 4 models", h(4 * HVPS_PER_MODEL * r["s_per_hvp"]) if r.get("s_per_hvp") else None,
                f"4 x {HVPS_PER_MODEL} HVPs x measured s/HVP"))
    out.append(("SFT x 2 LRs x 4 models (300 steps)", h(8 * STEPS * r["sft_step_s"]) if r.get("sft_step_s") else None,
                f"8 x 300 steps x ({SFT_EXAMPLES} GSM8K examples x mean tokens / training tok/s)"))
    g, tr = r.get("grpo_gen_s"), r.get("grpo_train_s")
    out.append(("GRPO k = 1 x 2 seeds x 4 models (300 steps)", h(8 * STEPS * (g + tr)) if g else None,
                "8 x 300 x (measured gen + train s/step)"))
    out.append(("GRPO k = 4 x 4 models (300 steps)", h(4 * STEPS * (g + 4 * tr)) if g else None,
                "4 x 300 x (gen + 4 x train s/step; training time assumed linear in k)"))
    e = r.get("gsm_eval_s_per_problem")
    out.append(("GSM8K test pass@1/8, 24 models", h(24 * GSM8K_TEST * e) if e else None,
                "24 x 1,319 problems x measured s/problem"))
    out.append(("val_fwe L512, 24 models", h(24 * 16 * r["l32_s"]) if r.get("l32_s") else None,
                "24 x 16 x measured L32 seconds"))
    out.append(("lm-eval (3 tasks), 24 models", h(24 * r["lmeval_s"]) if r.get("lmeval_s") else None,
                "24 x measured lm-eval seconds"))
    return out
```
