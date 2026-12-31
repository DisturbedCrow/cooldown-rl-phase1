"""Phase 1.6 P1.1 analysis (PREREG P1.1): does pre-fine-tuning directional curvature predict forgetting per move?

    python -m analysis.phase16.predictor

Inputs (committed logs only): θ₀ curvature ``results/phase16/curv/*/curv-<label>.json`` (tools/p16_curv.py theta0),
realised-direction curvature ``results/phase16/cu/*/cu-<run>.json``, and the fine-tuned runs' logged forgetting:
  SFT   W2 / W2x / W2y (results/phase15) and P1.0's new D, A runs on seeds 3-5 (results/phase16/sft; P1.0's
        re-executions are not extra points): Δ = eval step-300 ``loss_val_fwe`` − step 0, ‖Δθ‖ = ``update_norm``, KL =
        ``kl_exact`` at 300;
  RL k = 1  W1 / W1b / W1c ``loss.json`` (val_fwe on L512), ‖Δθ‖ = steps.jsonl step-300 ``update_norm``, KL = W1's
        ``kl_exact``; KL-penalty and X1 runs excluded (other objective / other tasks);
  RL k > 1  W5 / A31 (results/phase15/w5) and P1.2 (results/phase16/k): on-run ``loss.json``; KL from P1.3 / P1.2's
        measurement (results/phase16/fm).
P = ½ c(g_alg) ‖Δθ‖² (c(g_SFT) for SFT, c(g_RL) for RL, the θ₀ ``final`` mean of R10), Q_tr = ½ (trace/d) ‖Δθ‖².
Per algorithm and pooled: Spearman ρ (all points) and the log-log OLS (slope, R²; Δ ≤ 0 excluded and listed) of
Δ val_fwe on X ∈ {P, Q_tr, kl_exact, ‖Δθ‖²}. Tables: c(g)_B/c(g)_C vs trace_B/trace_C per seed; c(u)/c(g_alg) and
cos(u, g_alg) per run. Writes results/phase16/predictor/predictor.json and analysis/phase16/PREDICTOR.md.
"""
import json
import math
from pathlib import Path
import re
import statistics

ROOT = Path(__file__).resolve().parents[2]
RES15, RES16 = ROOT / "results/phase15", ROOT / "results/phase16"
OUT = RES16 / "predictor"
MD = ROOT / "analysis/phase16/PREDICTOR.md"
NAME = re.compile(r"-n-s(\d+)-([A-Za-z0-9]+)-lr([0-9.]+(?:e-?[0-9]+)?)")


def read_jsonl(path):
    p = Path(path)
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def parse(name):
    m = NAME.search(name)
    if not m:
        return None
    return int(m.group(1)), m.group(2), float(m.group(3))


# ---- statistics (no scipy) -----------------------------------------------------------------------------------

def ranks(xs):
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    r = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return r


def pearson(xs, ys):
    mx, my = statistics.fmean(xs), statistics.fmean(ys)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    sxx, syy = sum((x - mx) ** 2 for x in xs), sum((y - my) ** 2 for y in ys)
    return sxy / math.sqrt(sxx * syy) if sxx and syy else float("nan")


def spearman(xs, ys):
    return pearson(ranks(xs), ranks(ys)) if len(xs) >= 3 else float("nan")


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


# ---- inputs -----------------------------------------------------------------------------------------------------

def invalid_files():
    """Result files excluded by a dated amendment (configs/phase16/invalid_results.json; PREREG A38)."""
    p = ROOT / "configs/phase16/invalid_results.json"
    return set(json.loads(p.read_text())["files"]) if p.exists() else set()


def theta0_table():
    """label -> θ₀ record (the newest finished file per label; files invalidated by an amendment are skipped)."""
    out, bad = {}, invalid_files()
    for f in sorted(RES16.glob("curv/*/curv-*.json")):
        if "smoke" in f.parent.name or str(f.relative_to(ROOT)) in bad:
            continue
        d = json.loads(f.read_text())
        if d.get("finished"):
            out[d["label"]] = d
    return out


def cu_table():
    out = {}
    for f in sorted(RES16.glob("cu/*/cu-*.json")):
        d = json.loads(f.read_text())
        if d.get("ok"):
            out[d["run"]] = d
    return out


def kl_from_passk(path):
    try:
        return json.loads(Path(path).read_text())["kl"]["kl_exact"]
    except (OSError, KeyError, json.JSONDecodeError, TypeError):
        return None


def loss_delta(path, key="val_fwe"):
    try:
        d = json.loads(Path(path).read_text())
        return d["models"]["post"]["losses"][key] - d["models"]["pre"]["losses"][key]
    except (OSError, KeyError, json.JSONDecodeError, TypeError):
        return None


def step_norm(run_dirs, step=300):
    for d in run_dirs:
        rows = [r for r in read_jsonl(Path(d) / "steps.jsonl") if r.get("step") == step and "update_norm" in r]
        if rows:
            return rows[-1]["update_norm"]
    return None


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


def attach(points, theta0):
    for p in points:
        t = theta0.get(f"n-s{p['seed']}-{p['arm']}")
        if t is None:
            p.update(P=None, Q_tr=None, c_g=None)
            continue
        cg = t["c_sft"]["final"]["mean"] if p["alg"] == "SFT" else t["c_rl"]["final"]["mean"]
        p.update(c_g=cg, P=0.5 * cg * p["norm"] ** 2,
                 Q_tr=0.5 * t["trace"]["estimate"] / t["n_params"] * p["norm"] ** 2, trace=t["trace"]["estimate"])
        p["norm2"] = p["norm"] ** 2
    return points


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


def ratio_table(theta0):
    rows = []
    for s in range(6):
        b, c = theta0.get(f"n-s{s}-B"), theta0.get(f"n-s{s}-C")
        if not (b and c):
            continue
        rows.append({"seed": s, "trace_B/C": b["trace"]["estimate"] / c["trace"]["estimate"],
                     "c_sft_B/C": b["c_sft"]["final"]["mean"] / c["c_sft"]["final"]["mean"],
                     "c_rl_B/C": b["c_rl"]["final"]["mean"] / c["c_rl"]["final"]["mean"],
                     "lambda_B/C": b["lambda_max"]["estimate"] / c["lambda_max"]["estimate"]})
    return rows


def cu_vs_cg(cu, theta0):
    rows = []
    for run, d in sorted(cu.items()):
        p = parse(run)
        if p is None:
            continue
        seed, arm, _ = p
        t = theta0.get(f"n-s{seed}-{arm}")
        cg = None if t is None else (t["c_sft"] if d["alg"] == "sft" else t["c_rl"])["final"]["mean"]
        rows.append({"run": run, "alg": d["alg"], "c_u": d["c_u"], "c_g": cg, "ratio": d["c_u"] / cg if cg else None,
                     "cos_u_g": d["cos_u_g"], "norm": d["norm"]})
    return rows


def fmt(x, nd=3):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "—"
    return f"{x:.{nd}g}" if abs(x) < 1e-2 or abs(x) >= 1e4 else f"{x:.{nd}f}"


def markdown(res):
    L = ["# Phase 1.6 P1.1 — directional curvature at θ₀ and forgetting per move", "",
         "Generated by `analysis/phase16/predictor.py` from committed logs; do not edit. PREREG P1.1 / R10.", ""]
    th = res["theta0"]
    L += ["## θ₀ curvature (L32 = 32 × 1,024 held-out FineWeb-Edu tokens)", "",
          "| model | trace (n probes, rel se) | trace/d | λ_max (rel change) | c(g_SFT) (batch, spread) | c(g_RL) (batch, spread) | L32 |",
          "| --- | --- | --- | --- | --- | --- | --- |"]
    for lab in sorted(th, key=lambda x: (x.startswith("s-"), x)):
        t = th[lab]
        tr, lm, cs, cr = t["trace"], t["lambda_max"], t["c_sft"]["final"], t["c_rl"]["final"]
        L.append(f"| {lab} | {tr['estimate']:.1f} ({tr['n_probes']}, {tr['rel_stderr']:.4f}) | "
                 f"{tr['estimate'] / t['n_params']:.3e} | {lm['estimate']:.3f} ({lm['rel_change_last']:.1e}) | "
                 f"{cs['mean']:.4g} ({cs['batch']}, {cs['spread']:.3f}{' FLAG' if cs['flag'] else ''}) | "
                 f"{cr['mean']:.4g} ({cr['batch']}, {cr['spread']:.3f}{' FLAG' if cr['flag'] else ''}) | {t['loss_L32']:.4f} |")
    L += ["", "## Cooldown sharpens the fine-tuning directions more than the bulk? (B / C per seed)", "",
          "| seed | trace B/C | λ_max B/C | c(g_SFT) B/C | c(g_RL) B/C |", "| --- | --- | --- | --- | --- |"]
    for r in res["ratios"]:
        L.append(f"| {r['seed']} | {r['trace_B/C']:.3f} | {r['lambda_B/C']:.3f} | {r['c_sft_B/C']:.3f} | {r['c_rl_B/C']:.3f} |")
    L += ["", "## Δ val_fwe against each predictor (Spearman ρ on all points; log–log OLS on Δ > 0)", "",
          "| group | n | X | Spearman ρ | log–log slope | R² | excluded (Δ ≤ 0) |", "| --- | --- | --- | --- | --- | --- | --- |"]
    for g, d in res["fits"].items():
        for x in ("P", "Q_tr", "kl", "norm2"):
            e = d[x]
            ll = e["loglog"]
            L.append(f"| {g} | {e['n']} | {x} | {fmt(e['spearman'])} | {fmt(ll.get('slope'))} | {fmt(ll.get('r2'))} | "
                     f"{ll.get('excluded', 0)} |")
    L += ["", "## Realised direction vs initial gradient: c(u) / c(g_alg) and cos(u, g_alg)", "",
          "| run | alg | ‖Δθ‖ | c(u) | c(g_alg) | c(u)/c(g) | cos(u, g) |", "| --- | --- | --- | --- | --- | --- | --- |"]
    for r in res["cu_vs_cg"]:
        L.append(f"| {r['run']} | {r['alg']} | {r['norm']:.2f} | {fmt(r['c_u'], 4)} | {fmt(r['c_g'], 4)} | "
                 f"{fmt(r['ratio'])} | {fmt(r['cos_u_g'])} |")
    L += ["", f"Points: {len(res['points'])} runs (SFT {sum(p['alg'] == 'SFT' for p in res['points'])}, RL k=1 "
          f"{sum(p['alg'] == 'RL k=1' for p in res['points'])}, RL k>1 {sum(p['alg'] == 'RL k>1' for p in res['points'])}); "
          "every point with its inputs is in `results/phase16/predictor/predictor.json`."]
    return "\n".join(L) + "\n"


def main():
    theta0, cu = theta0_table(), cu_table()
    points = attach(sft_points() + rl_points(), theta0)
    usable = [p for p in points if p.get("P") is not None]
    res = {"theta0": theta0, "points": points, "fits": fits(usable), "ratios": ratio_table(theta0),
           "cu_vs_cg": cu_vs_cg(cu, theta0)}
    OUT.mkdir(parents=True, exist_ok=True)
    slim = {**res, "theta0": {k: {kk: vv for kk, vv in v.items() if kk not in ("loss_set",)} for k, v in theta0.items()}}
    for v in slim["theta0"].values():
        v["trace"] = {k: x for k, x in v["trace"].items() if k not in ("probes", "block_traces")}
    (OUT / "predictor.json").write_text(json.dumps(slim, indent=1) + "\n")
    if theta0:
        MD.write_text(markdown(res))
    print(json.dumps({"theta0": len(theta0), "points": len(points), "usable": len(usable), "cu": len(cu)}))
    return res


if __name__ == "__main__":
    main()
