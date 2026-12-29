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
          ("W5 — off-policy updates", "W5.md"),
          ("W6 — equivalence on six pretraining seeds (R5)", "R5.md"),
          ("Dose mediation", "MEDIATION.md"),
          ("W7 — Track S at SmolLM2's batch", "W7.md")]
GATES = ("G2", "G3", "G4", "G5", "G6")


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
    for m in re.finditer(r"^\*\*(A\d+) \(([^)]*)\)\.?\*\*\.?\s*(.*)$", text, flags=re.M):
        first = re.split(r"(?<=\.)\s", m.group(3).strip(), maxsplit=1)[0]
        out.append((m.group(1), m.group(2), first))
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
    print(f"docs/PHASE15.md: verdict {v}; {len(rows)} decisions; {len(amendments())} amendments")


if __name__ == "__main__":
    main()
