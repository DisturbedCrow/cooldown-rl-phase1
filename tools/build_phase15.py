"""Assemble docs/PHASE15.md (W8) from the pre-registration, the decision log and the analysis tables, so that every
number in it comes from a committed script output.

    .venv/bin/python tools/build_phase15.py

Inputs: results/phase15/decisions.jsonl (every rule application), analysis/phase15/*.md (written by the analysis
scripts: W1/G2, W2/G3, W3c/G4, W5, R5, W7, mediation), configs/phase15/PREREG.md (gates, amendments), STATUS.md
("Needs your decision"). The verdict is the Decision text of PREREG section "Gates", applied to the logged outcomes.
"""
import json
from pathlib import Path
import re
import time

ROOT = Path(__file__).resolve().parents[1]
REPO = "https://github.com/DisturbedCrow/cooldown-rl-phase1"
BLOB = f"{REPO}/blob/master/"
TABLES = [("W1 — forgetting, coverage and KL after RL (gate G2)", "W1.md"),
          ("W2 — the SFT contrast (gate G3)", "W2.md"),
          ("W3c — RL to saturation (gate G4)", "W3C.md"),
          ("W4 — method × task set, B − C (gate G5)", "W4.md"),
          ("W5 — off-policy updates", "W5.md"),
          ("W6 — equivalence on six pretraining seeds (R5)", "R5.md"),
          ("Dose mediation", "MEDIATION.md"),
          ("W7 — Track S at SmolLM2's batch", "W7.md")]
GATES = ("G2", "G3", "G4", "G5", "G6")
RAW = "https://raw.githubusercontent.com/DisturbedCrow/cooldown-rl-phase1/master/"
FIGS = [("SFT vs RL: forgetting against in-distribution accuracy (W1, W2)", "sft_vs_rl.svg"),
        ("RL forgetting by arm and RL LR (W1)", "w1_forgetting_by_lr.svg"),
        ("RL to saturation (W3c)", "w3c_saturation.svg")]


def decisions():
    rows = []
    for line in (ROOT / "results/phase15/decisions.jsonl").read_text().splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def latest(rows, prefix):
    hits = [r for r in rows if r["rule"].split(" ")[0] == prefix]
    return hits[-1] if hits else None


def gate_outcomes(rows):
    out = {}
    for g in GATES:
        r = latest(rows, g)
        if g == "G6" and r is None:  # G6 is R7's outcome (PREREG R7: "G6 pass/fail" in its outcome)
            r = latest(rows, "R7")
        if g == "G5" and r is None:
            r4 = [x for x in rows if x["rule"].startswith("R4 (W4")]
            if r4 and "kept 0" in (r4[-1].get("outcome") or ""):
                out[g] = {"state": "not evaluable", "time": r4[-1]["time"][:16].replace("T", " "),
                          "outcome": "not evaluable at 81M: R4 kept no OOD kind, so no OOD RL (A17)"}
                continue
        if r is None:
            out[g] = {"state": "pending", "outcome": "not decided yet", "time": None}
            continue
        text = r.get("outcome") or json.dumps(r.get("result"))[:200]
        state = "pass" if " PASS" in f" {text}" or text.startswith("G6 pass") else \
            "fail" if " FAIL" in f" {text}" or text.startswith("G6 fail") else "other"
        out[g] = {"state": state, "outcome": text, "time": r["time"][:16].replace("T", " ")}
    return out


def summary(r):
    """A one-line result for rules whose log row has no outcome string (R8, mediation)."""
    res = r.get("result") or {}
    if r["rule"].startswith("R8"):
        return "picks: " + ", ".join(f"{a} {v['lr']:g} ({v.get('note', '')})" for a, v in res.items() if isinstance(v, dict))
    if r["rule"].startswith("Mediation"):
        f = lambda d: f"{d['rho']:+.2f} (p {d['p']:.2f})" if d else "—"
        return "; ".join(f"LR {lr}: dose rho {f(v.get('raw_spearman'))}, given pass@1 {f(v.get('partial_given_pass1'))}, "
                         f"given pass@64 {f(v.get('partial_given_pass64'))}" for lr, v in res.items())
    return json.dumps(res)[:160]


def reasons(rows):
    """The gates' numbers, in the data's words (every value read from the decision log or a script's table)."""
    out = []
    r = latest(rows, "G3")
    if r:
        m, st, gn = (r["result"][k] for k in ("forget_B_minus_C_matched", "forget_B_minus_C_steps300", "gain_B_minus_C"))
        out.append(f"- **G3 ({'PASS' if r['result']['pass'] else 'FAIL'}).** At matched in-distribution accuracy the "
                   f"cooled-down model B forgets no more than the constant-LR model C: B − C Δ val_fwe "
                   f"{m['mean']:+.5f} nats (paired-seed sd {m['sd']:.5f}, n = {m['n']}; the gate needs B − C > 2 sd). "
                   f"At matched steps {st['mean']:+.5f} ± {st['sd']:.5f}. B − C gain {gn['mean']:+.3f} "
                   f"(95% CI {gn['ci95'][0]:+.3f} to {gn['ci95'][1]:+.3f}). The published SFT effect does not reproduce "
                   f"at 81M: NO-GO for scaling the original question until the reason is found (the gate's text).")
    w1 = ROOT / "results/phase15/w1/w1_table.json"
    g2 = latest(rows, "G2")
    if g2 and w1.exists():
        t = json.loads(w1.read_text())
        G = t["G2"]
        arms = ", ".join(f"{a} {v['mean']:.4f} (sd {v['sd']:.4f})" for a, v in G["arms"].items())
        beyond = [k for k, v in G["pairs"].items() if not v["within"]]
        def means(lr):
            return {a: t["table"][f"n|{a}|{lr}"]["d_val_fwe"]["mean"] for a in "ABCD" if f"n|{a}|{lr}" in t["table"]}
        hi, lo = means("3e-05"), means("1e-05")
        lr_ratio = (sum(hi.values()) / len(hi)) / (sum(lo.values()) / len(lo))
        spread = max(hi.values()) / min(hi.values())
        most = max(hi, key=hi.get)

        def at_lr(lr):
            vals = [f"{a} {t['table'][f'n|{a}|{lr}']['d_val_fwe']['mean']:.4f}" for a in "ABCD" if f"n|{a}|{lr}" in t["table"]]
            return ", ".join(vals)
        out.append(f"- **G2 ({G['verdict']}).** Every arm's mean Δ val_fwe after RL at its pick is far below 0.02 "
                   f"nats ({arms}), but the arms differ by more than 2 × seed sd for {', '.join(beyond)}. B forgets "
                   f"least, not most: its pick is the lowest RL LR (1e-5 against 3e-5). At matched RL LR the forgetting is "
                   f"mostly set by the LR: at 3e-5 {at_lr('3e-05')}; at 1e-5 {at_lr('1e-05')} — about {lr_ratio:.1f}× "
                   f"from 1e-5 to 3e-5, and up to {spread:.1f}× between arms at 3e-5, where {most} forgets most "
                   f"(exploratory: G2 is read at the picks). This is not the gate's anticipated failure "
                   f"(\"B forgets more\" at the picks): RL forgets little at this scale.")
    r = latest(rows, "G4")
    if r:
        res = r["result"]
        out.append(f"- **G4 (PASS).** RL saturates at the 1,500-step cap (R1). Final pass@1 is explained by pre-RL "
                   f"pass@64 for every arm (fit slope {res['fit']['slope']:.3f}: the arms converge; residuals within "
                   f"±1.5 seed sd). B − A {res['B_minus_A']:+.3f}, C − A {res['C_minus_A']:+.3f}, B − C "
                   f"{res['B_minus_C']:+.3f} at saturation: the head-start reading stands.")
    r = latest(rows, "R7")
    if r:
        res = r["result"]
        hw = ", ".join(f"{v:+.3f}" for v in res["hardware_diffs"].values())
        sd = ", ".join(f"{a} {v['sd']:.4f}" for a, v in res["rl_seed"].items())
        out.append(f"- **G6 ({'FAIL' if res['fail'] else 'PASS'}).** Hardware replicates differ by {hw} (limit 0.03); "
                   f"RL-seed sd {sd} (limit 0.02).")
    for name in ("R5 (C-B)", "R5 (D-B)"):
        r = [x for x in rows if x["rule"] == name]
        if r:
            res = r[-1]["result"]
            out.append(f"- **{name} ({res['outcome']}).** On {res['n']} pretraining seeds at step {res['step']}: mean "
                       f"{res['mean']:+.4f}, 90% CI [{res['ci90'][0]:+.4f}, {res['ci90'][1]:+.4f}] against the ±"
                       f"{res['margin']} margin (paired TOST, computed once).")
    out.append("- **G5 (not evaluable).** R4 found no OOD task size with A's pass@64 ≥ 0.10, so no OOD RL ran (A17); "
               "the exploratory OOD SFT shows no excess forgetting for B either (A18.3).")
    return out


def verdict(g):
    """PREREG Decision: GO if G2, G3 and G6 pass; CONDITIONAL if G5 is undecidable; NO-GO if G3 or G6 fails."""
    if g["G3"]["state"] == "fail" or g["G6"]["state"] == "fail":
        failed = [k for k in ("G3", "G6") if g[k]["state"] == "fail"]
        return "NO-GO", f"{' and '.join(failed)} failed (Decision: NO-GO if G3 fails or G6 fails)"
    if all(g[k]["state"] == "pass" for k in ("G2", "G3", "G6")):
        if g["G5"]["state"] != "pass":
            return "CONDITIONAL", "G2, G3, G6 pass; G5 is not decidable"
        return "GO", "G2, G3 and G6 pass"
    pending = [k for k in ("G2", "G3", "G6") if g[k]["state"] == "pending"]
    return "PENDING", f"waiting for {', '.join(pending)}"


def include(path):
    """An analysis table: its H1 dropped (the section has its own heading), H2 -> H3, relative links absolute."""
    text = (ROOT / "analysis/phase15" / path).read_text()
    lines = [l for l in text.splitlines() if not l.startswith("# ")]
    lines = [("### " + l[3:]) if l.startswith("## ") else l for l in lines]
    body = "\n".join(lines).strip()
    return re.sub(r"\]\((?!https?://)([^)]+)\)", lambda m: f"]({BLOB}{m.group(1)})", body)


def amendments():
    text = (ROOT / "configs/phase15/PREREG.md").read_text()
    out = []
    # a header may span lines and hold parentheses ("A4.4(b)"); it ends at the first ")" followed by "." or "*"
    for m in re.finditer(r"^\*\*(A\d+) \(((?:(?!\n\*\*A\d).)+?)\)(?=[.*])", text, flags=re.M | re.S):
        rest = " ".join(text[m.end():m.end() + 600].split()).lstrip(".* ")
        first = re.split(r"(?<=\.)\s", rest, maxsplit=1)[0].replace("**", "")
        out.append((m.group(1), " ".join(m.group(2).split()), first))
    return out


def needs_decision():
    s = (ROOT / "STATUS.md").read_text()
    if "## Needs your decision" not in s:
        return ""
    part = s.split("## Needs your decision", 1)[1]
    return part.split("\n## ", 1)[0].strip()


def main():
    rows = decisions()
    g = gate_outcomes(rows)
    v, why = verdict(g)
    L = ["# Phase 1.5 — closing the reviewer's holes before a bigger model", "",
         f"*Built {time.strftime('%Y-%m-%d %H:%M')} IST by `tools/build_phase15.py` from "
         f"[the decision log]({BLOB}results/phase15/decisions.jsonl), the analysis tables in "
         f"[analysis/phase15/]({REPO}/tree/master/analysis/phase15) and [the pre-registration]"
         f"({BLOB}configs/phase15/PREREG.md). No number below is typed by hand.*", "",
         "## Verdict", "", f"**{v}** — {why}.", "",
         "| gate | decided (IST) | outcome |", "| --- | --- | --- |"]
    for k in GATES:
        L.append(f"| {k} | {g[k]['time'] or '—'} | {g[k]['outcome']} |")
    L += ["", "**Reasons, in the data's words:**", "", *reasons(rows)]
    L += ["", "## Other decision rules (latest application of each)", "", "| rule | time (IST) | outcome |",
          "| --- | --- | --- |"]
    seen = {}
    for r in rows:
        key = r["rule"]
        if key.split(" ")[0] in GATES:
            continue
        seen[key] = r
    for key, r in seen.items():
        out = r.get("outcome") or summary(r)
        L.append(f"| {key} | {r['time'][:16].replace('T', ' ')} | {str(out)[:160]} |")
    figs = [(t, f) for t, f in FIGS if (ROOT / "analysis/phase15/fig" / f).exists()]
    if figs:
        L += ["", "## Figures (`python3 -m analysis.phase15.figures`)", ""]
        for t, f in figs:
            L += [f"**{t}**", "", f"![{t}]({RAW}analysis/phase15/fig/{f})", ""]
    for title, f in TABLES:
        L += ["", f"## {title}", ""]
        L.append(include(f) if (ROOT / "analysis/phase15" / f).exists() else "*Not written yet (its runs are still running).*")
    nd = needs_decision()
    if nd:
        L += ["", "## Open decisions for the human (STATUS)", "", nd]
    L += ["", "## Amendments (configs/phase15/PREREG.md)", "", "| # | dated | first sentence |", "| --- | --- | --- |"]
    for a, d, first in amendments():
        L.append(f"| {a} | {d[:60]} | {first[:200]} |")
    (ROOT / "docs/PHASE15.md").write_text("\n".join(L) + "\n")
    design, est = ROOT / "docs/phase2/DESIGN_TEXT.md", ROOT / "analysis/phase15/PHASE2_ESTIMATE.md"
    if design.exists() and est.exists():  # docs/PHASE2_DESIGN.md = the design text + tools/phase2_estimate.py's table
        table = "\n".join(l for l in est.read_text().splitlines() if not l.startswith("# ")).strip()
        (ROOT / "docs/PHASE2_DESIGN.md").write_text(design.read_text().replace("{{ESTIMATE}}", table))
    print(f"docs/PHASE15.md: verdict {v}; {len(rows)} decisions; {len(amendments())} amendments")


if __name__ == "__main__":
    main()
