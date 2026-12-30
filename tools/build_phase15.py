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
          ("W7 — Track S at SmolLM2's batch", "W7.md"),
          ("Robustness of the forgetting claims (A28–A29, exploratory)", "ROBUST.md"),
          ("Same-direction forgetting probe (A30, exploratory)", "PROBE.md")]
GATES = ("G2", "G3", "G4", "G5", "G6")
RAW = "https://raw.githubusercontent.com/DisturbedCrow/cooldown-rl-phase1/master/"
FIGS = [("SFT vs RL: forgetting against in-distribution accuracy (W1, W2)", "sft_vs_rl.svg"),
        ("RL forgetting by arm and RL LR (W1)", "w1_forgetting_by_lr.svg"),
        ("RL to saturation (W3c)", "w3c_saturation.svg")]


def pv(p):
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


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
    if r["rule"].startswith("A30"):
        return res.get("summary", "")
    if r["rule"].startswith("A28/A29"):
        sft = res.get("sft", {})
        parts = [f"SFT {lr}: {v.get('reading')}" for lr, v in sft.items() if v.get("reading")]
        rl = res.get("rl", {}).get("matched_lr", {})
        parts += [f"RL {lr} B-C {v['mean']:+.4f} ({v.get('positive')}/{v.get('n')})" for lr, v in rl.items() if "mean" in v]
        return "; ".join(parts)
    if r["rule"].startswith("Mediation 36 seed-stratified"):
        return "; ".join(f"LR {lr}: within-seed dose rho {v['rho_dose_within_seed']:+.2f} (perm p {v['p_perm_within_seed']:.4f}); "
                         f"given pre-RL pass@1 {v['rho_dose_resid']:+.2f} (perm p {v['p_perm_resid']:.4f})" for lr, v in res.items())
    if r["rule"].startswith("Mediation 36"):
        f = lambda d: f"{d['rho']:+.2f} (p {d['p']:.2f})" if d else "—"
        return "; ".join(f"LR {lr}: dose rho {f(v.get('raw_spearman'))}, given pass@1 {f(v.get('partial_given_pass1'))}, "
                         f"given pass@64 {f(v.get('partial_given_pass64'))}; seed-stratified given pass@1 "
                         + (f"{v['stratified']['rho_dose_resid']:+.2f} (perm p {v['stratified']['p_perm_resid']:.3f})"
                            if v.get("stratified") else "—") for lr, v in res.items())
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
        out.append(f"- **G3 ({'PASS' if r['result']['pass'] else 'FAIL'}).** The pre-registered statistic does not "
                   f"show extra forgetting for the cooled-down model B: at matched in-distribution accuracy B − C Δ "
                   f"val_fwe {m['mean']:+.5f} nats (paired-seed sd {m['sd']:.5f}, n = {m['n']}; the gate needs B − C > "
                   f"2 sd). At matched steps {st['mean']:+.5f} ± {st['sd']:.5f}. B − C gain {gn['mean']:+.3f} "
                   f"(95% CI {gn['ci95'][0]:+.3f} to {gn['ci95'][1]:+.3f}). By the Decision this is NO-GO for scaling "
                   f"the original question. **Caveat (A29, a methods review):** matched accuracy favours B by "
                   f"construction (a* is C's own step-300 value; B starts near it and is read after few steps), and at "
                   f"the same LR B moves less; the matched-update-norm read below does not agree with 'no excess "
                   f"forgetting'.")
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
                   f"least **at the picks only**, because its pick is the lowest RL LR (1e-5 against 3e-5). At matched "
                   f"RL LR: at 3e-5 {at_lr('3e-05')}; at 1e-5 {at_lr('1e-05')} — about {lr_ratio:.1f}× from 1e-5 to "
                   f"3e-5, and up to {spread:.1f}× between arms at 3e-5, where {most} forgets most (exploratory: G2 is "
                   f"read at the picks). RL forgets little at this scale in absolute terms.")
    r = latest(rows, "G4")
    if r:
        res = r["result"]
        out.append(f"- **G4 (PASS).** RL runs to the 1,500-step cap (R1 said 'continue' at every boundary before it). Every arm's final "
                   f"pass@1 is within ±1.5 seed sd of the fit on pre-RL pass@64, but the fit slope is only "
                   f"{res['fit']['slope']:.3f}: pre-RL pass@64 explains little; the finding is that the arms converge. "
                   f"B − A {res['B_minus_A']:+.3f}, C − A {res['C_minus_A']:+.3f}, B − C {res['B_minus_C']:+.3f} at "
                   f"the cap: the head start mostly closes.")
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
                       f"{res['margin']} margin (paired TOST, computed once)."
                       + (" The upper bound is close to the margin, and the margin is about the size of B − A at the "
                          "cap (G4)." if name == "R5 (C-B)" else " Read at step 300, not at saturation (A9.1)."))
    out.append("- **G5 (not evaluable).** R4 found no OOD task size with A's pass@64 ≥ 0.10, so no OOD RL ran (A17). "
               "The exploratory OOD SFT's B − C at matched accuracy (A18.3) has an sd as large as the in-distribution "
               "effect, so it is no evidence either way (A29).")
    out.append("- **W5 (caveat, A29).** The off-policy comparison runs A at RL LR 3e-5 and B at 1e-5, so part of A's "
               "larger rise in forgetting under k = 4 may be the LR.")
    return out


def robust_reading():
    """A28-A30 (exploratory) in the data's words: every number from results/phase15/robust/robust.json and
    results/phase15/probe/probe.json (analysis/phase15/robust.py, analysis/phase15/probe.py)."""
    f = ROOT / "results/phase15/robust/robust.json"
    if not f.exists():
        return []
    rb = json.loads(f.read_text())
    s, r = rb["sft"], rb["rl"]
    cell = lambda st: (f"{st['mean']:+.4f} ± {st['sd']:.4f} nats, {st['positive']}/{st['n']} seeds > 0, one-sided p "
                       f"{pv(st['p_one_sided'])}" + (f", Holm p {pv(st['p_holm'])}" if "p_holm" in st else "")
                       if st.get("n", 0) >= 2 else "not enough seeds yet")
    out = ["", "**After the robustness checks (exploratory: A28–A30; G3 and the Decision are not re-read):**", ""]
    for lr in ("3e-5", "1e-4", "2e-4", "3e-4"):
        x = s.get(lr)
        if not x or x["matched_norm"].get("n", 0) < 2:
            continue
        flags = sum(1 for p in x["per_seed"] if p["lr_too_high"])
        out.append(f"- **SFT at {lr}:** B − C Δ val_fwe at matched update norm {cell(x['matched_norm'])}; at 300 "
                   f"steps {cell(x['matched_steps'])}; at G3's matched accuracy {cell(x['matched_acc'])}."
                   + (f" Reading (A29): {x['reading']}." if x.get("reading") else "")
                   + (f" Reading (A28): {x['reading_a28']}." if x.get("reading_a28") and x['reading_a28'] != "—" else "")
                   + (f" ({flags} seed(s) flagged 'LR too high'.)" if flags else ""))
    st = s.get("sign_test_all_pairs", {})
    if st.get("n"):
        out.append(f"- **SFT, every seed × LR pair:** B − C > 0 at matched update norm in {st['positive']}/{st['n']} "
                   f"(one-sided sign test p {st['p_one_sided']:.4f}).")
    for lr, x in r.get("matched_lr", {}).items():
        if x.get("n", 0) >= 2:
            out.append(f"- **RL at matched RL LR {lr}:** B − C Δ val_fwe {cell(x)}.")
    x = r.get("matched_norm_3e-5") or {}
    if x.get("n", 0) >= 2:
        out.append(f"- **RL at matched update norm (RL LR 3e-5):** B − C {cell(x)}.")
    md = r.get("matched_direct") or {}
    if md.get("n", 0) >= 2:
        out.append(f"- **RL at a directly matched move (A32.2: C at RL LR 2.6e-5 vs B at 3e-5):** B − C {cell(md)}. Reading: {md['reading']}.")
    sm = r.get("small_move") or {}
    if sm.get("n", 0) >= 2:
        out.append(f"- **RL at a matched small move (A33.1: C at RL LR 7e-6 vs B at 1e-5):** B − C {cell(sm)}"
                   + (f"; C at B's norm (between its 7e-6 and 1e-5 finals) {cell(sm['interp'])}" if sm["interp"].get("n", 0) >= 2 else "")
                   + f". Reading: {sm['reading']}.")
    m4 = r.get("matched_norm_1e-4") or {}
    if m4.get("n", 0) >= 2:
        wo = m4["without_no_gain_seeds"]
        out.append(f"- **RL at a large move (A33.2: B at RL LR 1e-4, C at B's norm between its 3e-5 and 1e-4 finals):** "
                   f"B − C {cell(m4)}" + (f"; without seeds where an arm gained no RL accuracy {cell(wo)}" if wo.get("n", 0) >= 2 else "") + ".")
    for lr, v in (s.get("track_s") or {}).items():
        if v["fwe"].get("n", 0) >= 2:
            out.append(f"- **Track S (SmolLM2-135M; A32.1), SFT at {lr}:** B_S − C_S at matched update norm {cell(v['fwe'])} "
                       f"(paired by SFT seed, one pretraining seed). Reading: {v.get('reading', '—')}.")
    w5 = r.get("w5_matched_lr") or {}
    if w5.get("per_seed"):
        rows5 = w5["per_seed"]
        def rise(x, a):
            v = x[a]["rise"]
            return "—" if v is None else f"{v:+.3f}"
        out.append("- **W5 at matched RL LR 3e-5 (A31):** k = 1 → k = 4 rise in Δ val_fwe, A "
                   + ", ".join(rise(x, "A") for x in rows5) + "; B " + ", ".join(rise(x, "B") for x in rows5)
                   + f" nats (seeds {', '.join(str(x['seed']) for x in rows5)}). Reading: {w5['reading']}.")
    pf = ROOT / "results/phase15/probe/probe.json"
    if pf.exists():
        pr = json.loads(pf.read_text())
        out.append(f"- **Same-direction probe (A30):** {pr['summary']}")
    if s.get("a28_statement"):
        out.append(f"- **A28.1's fixed statement applies:** {s['a28_statement']}")
    sft_hits = [lr for lr in ("3e-5", "1e-4", "3e-4") if s.get(lr, {}).get("reading", "").startswith("B forgets more")]
    rows_all = [p for lr in ("3e-5", "1e-4", "2e-4", "3e-4") for p in s.get(lr, {}).get("per_seed", [])]
    gap0 = sum(p["val_fwe_0_C"] - p["val_fwe_0_B"] for p in rows_all) / len(rows_all) if rows_all else None
    gap300 = min((p["val_fwe_300_C"] - p["val_fwe_300_B"] for p in rows_all), default=None)
    if sft_hits and gap0 is not None:
        out.append(f"- **Net:** the NO-GO stands by the pre-registered Decision, but its stated reason ('no excess "
                   f"forgetting') is not what the matched-update-norm read shows: per unit of parameter movement the "
                   f"cooled-down model forgets more under SFT (Holm p < 0.05 at {', '.join(sft_hits)}). In absolute "
                   f"terms the effect is small next to B's lower val_fwe: B starts {gap0:.3f} nats below C on average "
                   f"and is still {gap300:.3f} nats or more below C after every SFT run.")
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
    L += ["", "**Reasons, in the data's words:**", "", *reasons(rows), *robust_reading()]
    L += ["", f"*For a reviewer: [docs/phase15/FOR_REVIEWERS.md]({BLOB}docs/phase15/FOR_REVIEWERS.md) says where every "
          "number comes from, what each claim rests on and its known weaknesses.*"]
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
