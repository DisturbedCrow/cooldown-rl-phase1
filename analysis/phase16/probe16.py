"""Phase 1.6 P1.4 analysis (PREREG P1.4): ΔL(X + t·d) for shared directions d, with the 8-draw random control.

    python -m analysis.phase16.probe16

Input: results/phase16/probe/*/probe-s<k>.json (tools/p16_probe.py). For each seed, direction type T (SFT 3e-5, SFT
1e-4, RL 3e-5), direction owner Y and t ∈ {1, 2}: ΔL(X + t·d_Y^T) = L(X + t·d) − L(X) on L512 val_fwe for every base
X; random mean over the 8 draws (sd beside it). Ratios B/C, B/D, D/C per (seed, T, Y, t) and for the random mean;
per (T, t, Y): one-sided sign tests B > C, B > D across seeds and a two-sided sign test for D vs C; the PREREG
reading per (T, t): "holds" iff B > C and B > D on every seed for every Y and D − C has no consistent sign
(positive on ≤ 4 of 6 and negative on ≤ 4 of 6 seeds, for every Y). Writes results/phase16/probe/probe16.json and
analysis/phase16/PROBE16.md.
"""
import json
import math
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results/phase16/probe"
MD = ROOT / "analysis/phase16/PROBE16.md"
TYPES = ("sft3e-5", "sft1e-4", "rl3e-5")


def sign_one(k, n):
    return sum(math.comb(n, i) for i in range(k, n + 1)) / 2 ** n if n else None


def sign_two(k, n):
    if not n:
        return None
    lo = min(k, n - k)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(0, lo + 1)) / 2 ** n)


def load():
    out = {}
    for f in sorted(RES.glob("*/probe-s*.json")):
        d = json.loads(f.read_text())
        if d.get("finished"):
            out[d["seed"]] = d
    return out


def deltas(d):
    """{(T, Y, t): {X: ΔL}}, {(T, t): {X: (mean, sd) over the 8 random draws}}."""
    shared, rand = {}, {}
    for x, got in d["losses"].items():
        base = got["base"]
        for key, v in got.items():
            if key == "base":
                continue
            if key.startswith("rand-"):
                t_name, i, t = key[5:].split("|")
                rand.setdefault((t_name, int(t)), {}).setdefault(x, []).append(v - base)
            else:
                t_name, y, t = key.split("|")
                shared.setdefault((t_name, y, int(t)), {})[x] = v - base
    rstat = {k: {x: (statistics.fmean(v), statistics.stdev(v) if len(v) > 1 else None) for x, v in xs.items()}
             for k, xs in rand.items()}
    return shared, rstat


def main():
    seeds = load()
    rows, rrows = [], []
    for s, d in sorted(seeds.items()):
        shared, rstat = deltas(d)
        for (t_name, y, t), xs in sorted(shared.items()):
            row = {"seed": s, "type": t_name, "dir": y, "t": t, **{f"d_{x}": v for x, v in xs.items()},
                   "norm": d["norms"].get(f"{t_name}|{y}")}
            for a, b in (("B", "C"), ("B", "D"), ("D", "C")):
                if a in xs and b in xs and xs[b]:
                    row[f"{a}/{b}"] = xs[a] / xs[b]
            rows.append(row)
        for (t_name, t), xs in sorted(rstat.items()):
            row = {"seed": s, "type": t_name, "t": t, "norm": d["random_norm"].get(t_name),
                   **{f"rand_{x}": m for x, (m, _) in xs.items()}, **{f"rand_sd_{x}": sd for x, (_, sd) in xs.items()}}
            for a, b in (("B", "C"), ("B", "D"), ("D", "C")):
                if a in xs and b in xs and xs[b][0]:
                    row[f"{a}/{b}"] = xs[a][0] / xs[b][0]
            rrows.append(row)
    tests, readings = [], {}
    for t_name in TYPES:
        for t in (1, 2):
            ok_all = True
            ys = sorted({r["dir"] for r in rows if r["type"] == t_name and r["t"] == t})
            for y in ys:
                sel = [r for r in rows if r["type"] == t_name and r["t"] == t and r["dir"] == y
                       and all(f"d_{a}" in r for a in "BCD")]
                n = len(sel)
                bc = sum(r["d_B"] > r["d_C"] for r in sel)
                bd = sum(r["d_B"] > r["d_D"] for r in sel)
                dc_pos = sum(r["d_D"] > r["d_C"] for r in sel)
                dc_neg = sum(r["d_D"] < r["d_C"] for r in sel)
                tests.append({"type": t_name, "t": t, "dir": y, "n": n, "B>C": bc, "p_B>C": sign_one(bc, n),
                              "B>D": bd, "p_B>D": sign_one(bd, n), "D>C": dc_pos, "p_D_vs_C_two_sided": sign_two(dc_pos, n),
                              "mean_B/C": statistics.fmean(r["B/C"] for r in sel) if sel else None,
                              "mean_D/C": statistics.fmean(r["D/C"] for r in sel) if sel else None})
                if not (n and bc == n and bd == n and dc_pos <= 4 and dc_neg <= 4):
                    ok_all = False
            readings[f"{t_name}|t={t}"] = "holds" if ys and ok_all else ("does not hold" if ys else "no data")
    res = {"seeds": sorted(seeds), "rows": rows, "random": rrows, "tests": tests, "readings": readings}
    RES.mkdir(parents=True, exist_ok=True)
    (RES / "probe16.json").write_text(json.dumps(res, indent=1) + "\n")
    MD.write_text(markdown(res))
    print(json.dumps({"seeds": res["seeds"], "rows": len(rows), "readings": readings}))
    return res


def f(x, nd=4):
    return "—" if x is None else f"{x:+.{nd}f}"


def markdown(res):
    L = ["# Phase 1.6 P1.4 — same-direction probe with SFT and RL directions, D added, 8 random draws", "",
         "Generated by `analysis/phase16/probe16.py` from `tools/p16_probe.py`'s outputs; do not edit. ΔL = L(X + t·d) − "
         "L(X) on L512 `val_fwe` (nats), each base X its own θ₀; d = θ_final − θ₀ of arm Y's run.", "",
         "## Readings (PREREG P1.4)", ""]
    for k, v in res["readings"].items():
        L.append(f"- {k}: **{v}**")
    L += ["", "## Sign tests across seeds (per direction type, t and direction owner Y)", "",
          "| type | t | Y | n | B > C (p) | B > D (p) | D > C (two-sided p) | mean B/C | mean D/C |",
          "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in res["tests"]:
        pf = lambda p: "—" if p is None else f"{p:.3f}"
        mb = "—" if r["mean_B/C"] is None else f"{r['mean_B/C']:.2f}"
        md = "—" if r["mean_D/C"] is None else f"{r['mean_D/C']:.2f}"
        L.append(f"| {r['type']} | {r['t']} | {r['dir']} | {r['n']} | {r['B>C']} ({pf(r['p_B>C'])}) | {r['B>D']} "
                 f"({pf(r['p_B>D'])}) | {r['D>C']} ({pf(r['p_D_vs_C_two_sided'])}) | {mb} | {md} |")
    L += ["", "## Every ΔL (per seed)", "", "| seed | type | Y | t | ‖d‖ | ΔL(A + td) | ΔL(B + td) | ΔL(C + td) | ΔL(D + td) | B/C | B/D | D/C |",
          "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in res["rows"]:
        rr = lambda k: "—" if r.get(k) is None else f"{r[k]:.2f}"
        L.append(f"| {r['seed']} | {r['type']} | {r['dir']} | {r['t']} | {r['norm']:.2f} | {f(r.get('d_A'))} | "
                 f"{f(r.get('d_B'))} | {f(r.get('d_C'))} | {f(r.get('d_D'))} | {rr('B/C')} | {rr('B/D')} | {rr('D/C')} |")
    L += ["", "## Random directions (mean of 8 draws at the type's mean norm; sd in brackets)", "",
          "| seed | type | t | norm | A | B | C | D | B/C | D/C |", "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in res["random"]:
        cell = lambda x: "—" if r.get(f"rand_{x}") is None else f"{r[f'rand_{x}']:+.5f} ({r[f'rand_sd_{x}']:.5f})"
        rr = lambda k: "—" if r.get(k) is None else f"{r[k]:.2f}"
        L.append(f"| {r['seed']} | {r['type']} | {r['t']} | {r['norm']:.2f} | {cell('A')} | {cell('B')} | {cell('C')} | "
                 f"{cell('D')} | {rr('B/C')} | {rr('D/C')} |")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
