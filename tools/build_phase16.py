"""Builds docs/PHASE16.md from the generated Phase 1.6 tables (never typed numbers).

    .venv/bin/python tools/build_phase16.py

§A (Papers A and B, Part 1): analysis/phase16/{PREDICTOR,OFFPOLICY,PROBE16,QUANT16}.md and the figures of
analysis/phase16/fig/index.json; §P2 (Part 2 readiness): results/phase16/p2/*.json and the Part 2 jobs' outputs;
§C (Paper C, Part 3): analysis/phase16/PAPERC.md when it exists; the decision log (results/phase16/decisions.jsonl).
"""
import json
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[1]
GH = "https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/"
RAW = "https://raw.githubusercontent.com/DisturbedCrow/cooldown-rl-phase1/master/"


def include(path, title):
    p = ROOT / path
    if not p.exists():
        return [f"## {title}", "", f"*Not produced yet ({path}).*", ""]
    lines = p.read_text().splitlines()
    body = [("#" + x) if x.startswith("#") else x for x in lines[1:]]  # demote the file's own headings one level
    return [f"## {title}", "", f"*Included unchanged from [{path}]({GH}{path}) (generated; do not edit here).*", "", *body, ""]


def figures():
    idx = ROOT / "analysis/phase16/fig/index.json"
    if not idx.exists():
        return []
    out = ["## Figures", ""]
    for f in json.loads(idx.read_text()):
        out += [f"### {f['title']}", "", f"![{f['title']}]({RAW}{f['file']})", "", f"*{f['caption']}* Data: "
                + ", ".join(f"`{s}`" for s in f["sources"]), ""]
    return out


def part2():
    out = ["## Part 2 — 1.7B readiness (P2.1–P2.3)", ""]
    rec = ROOT / "results/phase16/p2/p21_hub_record.json"
    if rec.exists():
        d = json.loads(rec.read_text())
        out += [f"P2.1 Hub record ({d['checked']}): `{d['repo']}` @ `{d['revision'][:7]}`.", "",
                "| model | step | tokens seen | batch = mbs × acc × dp × seq | batch tokens | peak LR | decay starts | files / GB |",
                "| --- | --- | --- | --- | --- | --- | --- | --- |"]
        for size, m in d["models"].items():
            out.append(f"| {size} | {m['step']:,} | {m['tokens_seen']:,} | {m['micro_batch_size']} × "
                       f"{m['batch_accumulation_per_replica']} × {m['dp']} × {m['sequence_length']} | {m['batch_tokens']:,} | "
                       f"{m['peak_lr']} | {m['lr_scheduler'].get('lr_decay_starting_step'):,} | {m['files']} / "
                       f"{m['bytes'] / 1e9:.1f} |")
        out.append("")
    for job in ("p16-p2-convert-360M", "p16-p2-smoke-360M", "p16-p2-convert-1700M", "p16-p2-smoke-1700M"):
        for f in sorted((ROOT / "results/phase16/p2" / job).glob("*.json")):
            d = json.loads(f.read_text())
            out += [f"### {job}: `{f.name}`", "", "```json", json.dumps({k: v for k, v in d.items() if k not in
                                                                            ("generations", "model_config_merged")},
                                                                           indent=1, default=str)[:6000], "```", ""]
    cost = ROOT / "analysis/phase16/COST.md"
    if cost.exists():
        out += cost.read_text().splitlines()[1:] + [""]
    return out


def decisions():
    p = ROOT / "results/phase16/decisions.jsonl"
    rows = [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []
    out = ["## Decision log (results/phase16/decisions.jsonl)", "", "| time | rule | outcome | runs |", "| --- | --- | --- | --- |"]
    for r in rows:
        runs = r.get("runs_affected") or []
        out.append(f"| {r['time']} | {r['rule']} | {str(r['outcome'])[:160]} | {', '.join(runs[:4])}"
                   f"{' …' if len(runs) > 4 else ''} |")
    return out + [""]


def main():
    t = time.strftime("%Y-%m-%d %H:%M IST")
    L = [f"# Phase 1.6 — the last small-scale runs before 1.7B", "",
         f"*Generated {t} by [`tools/build_phase16.py`]({GH}tools/build_phase16.py) from committed results; pre-registration "
         f"[configs/phase16/PREREG.md]({GH}configs/phase16/PREREG.md) (R10–R14, amendments A34+); status: `STATUS.md`.*", "",
         "# §A — Papers A and B (Part 1)", ""]
    L += include("analysis/phase16/SFT_REPLICATES.md", "P1.0 — SFT finals re-executed with checkpoints kept")
    L += include("analysis/phase16/PREDICTOR.md", "P1.1 — directional curvature at θ₀ and the predictor P")
    L += include("analysis/phase16/OFFPOLICY.md", "P1.2 / P1.3 — off-policy dose and the zeroed-negative control")
    L += include("analysis/phase16/PROBE16.md", "P1.4 — probe with SFT and RL directions and the D arm")
    L += include("analysis/phase16/QUANT16.md", "P1.5 — 4-bit quantisation")
    L += figures()
    L += ["# §P2 — 1.7B readiness", ""] + part2()
    L += ["# §C — Paper C (Part 3)", ""] + include("analysis/phase16/PAPERC.md", "P3.1–P3.4")
    L += decisions()
    (ROOT / "docs/PHASE16.md").write_text("\n".join(L) + "\n")
    print("docs/PHASE16.md", len(L), "lines")


if __name__ == "__main__":
    main()
