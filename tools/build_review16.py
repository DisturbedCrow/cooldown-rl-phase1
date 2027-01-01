"""Assemble the Phase 1.6 review packs, one markdown file per Notion page: docs/phase16/review/ab/ (Papers A and B =
Part 1, with Part 2's 1.7B readiness) and docs/phase16/review/c/ (Paper C = Part 3).

    .venv/bin/python -m analysis.phase16.figs             # Part 1 figures (analysis/phase16/fig/*.png)
    .venv/bin/python -m analysis.phase16.review_figs16    # review figures (analysis/phase16/fig/review/*.png)
    .venv/bin/python tools/build_review16.py              # docs/phase16/review/{ab,c}/*.md + pages.json

Every number on these pages is copied from a generated file (docs/PHASE16.md, analysis/phase16/*.md, written by
scripts from the committed logs) or formatted here from results files (results/phase16/**/*.json, eval.jsonl,
steps.jsonl, decisions.jsonl). The hand-written pages ("where the reading could be wrong") state no number that is not
formatted from those files at build time. Relative links and images become absolute GitHub URLs (tools/build_review15
helpers), so a page reads the same on GitHub, in Notion or anywhere else.
"""
import json
from pathlib import Path
import re
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import build_review15 as B  # noqa: E402  (absolutize, headings, link, code, table, unwrap, notion_safe)
from analysis.phase16 import paperc as PC  # noqa: E402

link, table, code, section, include = B.link, B.table, B.code, B.section, B.include
RAW, HUB = B.RAW, B.HUB
R16 = ROOT / "results/phase16"
OUT = ROOT / "docs/phase16/review"
PAGES = {"ab": [], "c": []}
FIGS = {}
for idx in ("analysis/phase16/fig/index.json", "analysis/phase16/fig/review/index.json"):
    for f in json.loads((ROOT / idx).read_text()):
        FIGS[f["file"].split("/")[-1][:-4]] = f


def fig(name, script="analysis/phase16/review_figs16.py"):
    f = FIGS[name]
    if "/review/" not in f["file"]:
        script = "analysis/phase16/figs.py"
    return (f"![{f['title']}]({RAW}{f['file']})\n\n*{f['caption']}* Data: " +
            ", ".join(f"`{s}`" for s in f["sources"]) + f". Script: {link(script)}.\n")


def page(pack, slug, title, body):
    body = B.notion_safe(B.unwrap(body))
    d = OUT / pack
    d.mkdir(parents=True, exist_ok=True)
    PAGES[pack].append({"file": f"docs/phase16/review/{pack}/{slug}.md", "title": title})
    tables = len(re.findall(r"(?m)^\|.*\|\n\| ---", body))
    rows = len(re.findall(r"(?m)^\|", body))
    (d / f"{slug}.md").write_text(body.rstrip() + "\n")
    print(f"{pack}/{slug:30s} {len(body):7d} chars {tables:3d} tables {rows:4d} table lines {body.count('![')} images")
    assert tables <= 12 and rows <= 300, (slug, tables, rows)


def lines_between(path, start_pat, end_pat=None):
    src = (ROOT / path).read_text().splitlines()
    i = next(k for k, l in enumerate(src) if re.match(start_pat, l))
    j = next((k for k in range(i + 1, len(src)) if end_pat and re.match(end_pat, src[k])), len(src))
    return src[i:j]


def verbatim(path, start_pat, end_pat=None, top=2):
    body = "\n".join(lines_between(path, start_pat, end_pat))
    return "\n".join(B.headings(B.absolutize(body, str(Path(path).parent)).splitlines(), top)) + "\n"


def amendments(names):
    """The PREREG amendment paragraphs whose bold label starts with one of names (e.g. 'A39'), verbatim."""
    src = (ROOT / "configs/phase16/PREREG.md").read_text()
    am = src[src.index("\n## Amendments") + 1:]
    blocks = re.split(r"\n(?=\*\*A\d+)", am)
    out = [b.strip() for b in blocks if any(re.match(rf"\*\*{n}\b", b.strip()) for n in names)]
    return "\n\n".join(out) + "\n"


def jl(path):
    p = Path(path)
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def rounded(x):
    return B.rounded(x)


def decision_entries(keep):
    es = [e for e in jl(R16 / "decisions.jsonl") if keep(e)]
    L = []
    for i, e in enumerate(es, 1):
        L += [f"## {i}. {e['time'][:16].replace('T', ' ')} — {e['rule']}", ""]
        if e.get("outcome"):
            L += [f"**Outcome:** {e['outcome']}", ""]
        L += ["**Inputs:**", "", "```json", json.dumps(rounded(e.get("inputs")), ensure_ascii=False), "```", "",
              "**Result:**", "", "```json", json.dumps(rounded(e.get("result")), indent=1, ensure_ascii=False), "```", ""]
        if e.get("runs_affected"):
            L += [f"*Runs:* {', '.join(f'`{x}`' for x in e['runs_affected'][:12])}", ""]
    return len(es), "\n".join(L)


def f3(x):
    return "—" if x is None else f"{x:.3f}"


def s3(x):
    return "—" if x is None else f"{x:+.3f}"


def mean_sd(xs):
    xs = [x for x in xs if x is not None]
    if len(xs) < 2:
        return "—"
    return f"{statistics.fmean(xs):+.4f} ± {statistics.stdev(xs):.4f} (n {len(xs)})"


def rng(xs, nd=2):
    xs = [x for x in xs if x is not None]
    return f"{min(xs):.{nd}f}–{max(xs):.{nd}f}" if xs else "—"


REPO_MAP = f"""- Repository: {link('', 'github.com/DisturbedCrow/cooldown-rl-phase1')} (branch master, public). Checkpoints:
  [{HUB.split('/', 3)[3]}]({HUB}) (public; `runs/<run>/checkpoints/step_NNNNNN/`).
- Pre-registration and amendments: {link('configs/phase16/PREREG.md')}. Job definitions: {link('configs/phase16/jobs/')}.
- Generated report (every table): {link('docs/PHASE16.md')}; per-item tables: {link('analysis/phase16/')}.
- Per-run logs: `results/phase16/<wave>/<run>/` ({link('results/phase16/')}): `config.json`, `eval.jsonl` (every 25 steps),
  `steps.jsonl` (every step), `loss.json` / `fm.json` (measurements). Phase 1.5 runs reused: {link('results/phase15/')}.
- Decision log (every rule application, written by code): {link('results/phase16/decisions.jsonl')}.
- Training code: {link('rl/grpo.py')} (Dr. GRPO), {link('sft/sft.py')}, {link('train/pretrain.py')}; measurement:
  {link('analysis/measure/')}; queue: {link('tools/p16_dispatch.py')}."""


# ── Pack AB: Papers A and B (Part 1) + Part 2 ─────────────────────────────────────────────────────────────────────

def off():
    return json.loads((R16 / "offpolicy/offpolicy.json").read_text())


def ab_pages():
    o = off()
    st, b16 = o["sign_test"], o["p12b_k16"]
    body = f"""# Phase 1.6 review pack — Papers A and B (Part 1) and the 1.7B readiness (Part 2)

*Built {time.strftime('%Y-%m-%d %H:%M')} IST by {link('tools/build_review16.py')} from the committed results. Every
number on these pages comes from a committed log through a committed script; when a page and a generated table
disagree, the table is right. Paper C (Part 3) has its own pack.*

## What this pack is for

A reviewer (human or model) should be able to judge from these pages alone whether Phase 1.6's Part 1 readings follow
from the data, whether the 1.7B matrix is ready, and what to run next. The author's readings may be wrong: the last
page lists where, with the numbers to check.

## The project in one paragraph

Does the learning-rate cooldown at the end of pretraining change how a model forgets and learns under fine-tuning?
Track N is an 81M Llama pretrained on 1B tokens (six pretraining seeds). All arms branch from one stable run at 0.8B
tokens: **A** = that run (no cooldown), **B** = linear LR cooldown over the last 0.2B tokens, **C** = constant LR for
those tokens, **D** = the average of C's snapshots, **E05–E50** = cooldown over the last 5–50%. RL is Dr. GRPO on
synthetic arithmetic and sorting; SFT on solutions to the same tasks; forgetting is Δ `val_fwe` (change of held-out
FineWeb-Edu loss, nats). Track S repeats parts on SmolLM2-135M. Phase 1.5 found B forgets more than C per unit move;
Phase 1.6 Part 1 asks why (curvature, off-policy dose, shared directions, quantisation) before scaling to 1.7B.

## Part 1 items and their generated readings

- **P1.1** directional curvature at θ₀ against forgetting per move — page 6 (PREDICTOR.md).
- **P1.2 / P1.3** off-policy dose k and the zeroed-negative control — page 7. Pre-registered sign test (k ∈ {{2, 4, 8}}):
  {st['positive']}/{st['n']} pairs, one-sided p = {st['p_one_sided']:.3f}; with P1.2b's k = 16 (A42, no gate):
  {b16['sign_test_12']['positive']}/{b16['sign_test_12']['n']}, p = {b16['sign_test_12']['p_one_sided']:.3f}.
- **P1.4** same-direction probe — page 8 (the readings are quoted below).
- **P1.5** 4-bit quantisation — page 9.
- **Part 2** 1.7B readiness and the cost sheet — page 10; the human decision (a second GPU?) is open.

{section('analysis/phase16/PROBE16.md', 'Readings', 3, 'P1.4 readings (PROBE16.md)')}
{section('analysis/phase16/PREDICTOR.md', 'Cooldown sharpens', 3, 'P1.1: B / C curvature ratios per seed (PREDICTOR.md)')}
{fig('01_central_forgetting_vs_P_and_KL')}
## Where everything is

{REPO_MAP}

## Pages

{{PAGE_LIST}}
"""
    start = ("a00_start_here", "Phase 1.6 review pack — Papers A & B (Part 1) and 1.7B readiness (Part 2)", body)

    page("ab", "a01_design_rules", "1. Design, common definitions and rules (verbatim)", "\n".join([
        "# 1. Design, common definitions and rules (verbatim)", "",
        f"*Verbatim from {link('configs/phase16/PREREG.md')} (written 2026-12-31 before any Phase 1.6 GPU step) and, for "
        f"the carried-over rules, {link('configs/phase15/PREREG.md')}.*", "",
        verbatim("configs/phase16/PREREG.md", r"^## What had been seen", r"^## Part 1 "),
        "## Carried-over rules R1, R2, R3, R7 (Phase 1.5 PREREG, verbatim)", "",
        verbatim("configs/phase15/PREREG.md", r"^## R1 ", r"^## R4 ", 3),
        verbatim("configs/phase15/PREREG.md", r"^## R7 ", r"^## R8 ", 3),
    ]))
    page("ab", "a02_prereg_parts_1_2", "2. Pre-registration of Parts 1 and 2, and the money rule (verbatim)", "\n".join([
        "# 2. Pre-registration of Parts 1 and 2, and the money rule (verbatim)", "",
        verbatim("configs/phase16/PREREG.md", r"^## Part 1 ", r"^## Part 3 "),
        verbatim("configs/phase16/PREREG.md", r"^## Money", r"^## Amendments"),
    ]))
    page("ab", "a03_amendments", "3. Amendments A34–A42 (verbatim)", "\n".join([
        "# 3. Amendments A34–A42 (verbatim)", "",
        f"*Every amendment of {link('configs/phase16/PREREG.md')}, dated, each saying what data had been seen. A39–A42 "
        "were made during the runs at the human's instructions or after a fault (named in each).*", "",
        verbatim("configs/phase16/PREREG.md", r"^## Amendments"),
    ]))
    n, L = decision_entries(lambda e: e["rule"].startswith("R11"))
    page("ab", "a04_decision_log", "4. Decision log: R11 (off-policy run health) and R11-k16", "\n".join([
        "# 4. Decision log: R11 and R11-k16, every application verbatim", "",
        f"*{n} entries of {link('results/phase16/decisions.jsonl')} (written by {link('analysis/phase16/decide16.py')}); "
        "floats rounded to 5 significant digits here. R14 (lane arbitration) entries are in the Paper C pack.*", "", L]))
    page("ab", "a05_p10_sft", "5. P1.0 SFT finals re-executed with checkpoints kept", "\n".join([
        "# 5. P1.0 — SFT finals re-executed with checkpoints kept", "",
        section("docs/PHASE16.md", "P1.0", 2), include("analysis/phase16/SFT_REPLICATES.md", 2),
        fig("06_matched_move_by_arm_sft")]))
    page("ab", "a06_p11_predictor", "6. P1.1 directional curvature at θ₀ and the predictor P", "\n".join([
        "# 6. P1.1 — directional curvature at θ₀ and the predictor P", "",
        fig("01_central_forgetting_vs_P_and_KL"), fig("05_dose_response_per_move_vs_trace"),
        include("analysis/phase16/PREDICTOR.md", 2),
        "## A38: the curvature fault and the results it invalidated", "", amendments(["A38"]),
        "```json", (ROOT / "configs/phase16/invalid_results.json").read_text().strip(), "```", ""]))
    page("ab", "a07_p12_offpolicy", "7. P1.2 / P1.3 off-policy dose and the zeroed-negative control", "\n".join([
        "# 7. P1.2 / P1.3 — off-policy dose k and the zeroed-negative control", "",
        fig("02_offpolicy_dose"), fig("a07_p12_rise_with_k"), fig("a08_p12_measures_vs_k"), fig("a09_p12_dynamics_by_k"),
        include("analysis/phase16/OFFPOLICY.md", 2)]))
    page("ab", "a08_p14_probe", "8. P1.4 same-direction probe with SFT and RL directions and D", "\n".join([
        "# 8. P1.4 — same-direction probe", "", fig("03_probe_shared_directions"),
        include("analysis/phase16/PROBE16.md", 2)]))
    page("ab", "a09_p15_quant", "9. P1.5 4-bit quantisation robustness", "\n".join([
        "# 9. P1.5 — 4-bit quantisation robustness (R13)", "", fig("04_quantisation"),
        include("analysis/phase16/QUANT16.md", 2)]))
    p2 = "\n".join(lines_between("docs/PHASE16.md", r"^# §P2", r"^# §C")[1:])
    status = "\n".join(lines_between("STATUS.md", r"^## Needs human decision: second GPU", r"^## (?!Needs human decision: second)")[1:])
    page("ab", "a10_part2_readiness", "10. Part 2 — 1.7B readiness (P2.1–P2.3), cost sheet and the open decision", "\n".join([
        "# 10. Part 2 — 1.7B readiness (P2.1–P2.3), cost sheet and the open decision", "",
        "## The open human decision (STATUS.md, verbatim)", "", B.absolutize(status, "."), "",
        include("analysis/phase16/COST.md", 2),
        "## Every Part 2 measurement (docs/PHASE16.md §P2, verbatim)", "",
        "\n".join(B.headings(B.absolutize(p2, "docs").splitlines(), 3)), "",
        "## Amendments that shaped Part 2", "", amendments(["A37", "A40", "A41"])]))
    page("ab", "a11_code", "11. Code: how each Part 1 and Part 2 number is produced", "\n".join([
        "# 11. Code: how each number is produced (Parts 1 and 2)", "",
        "*Copied from the committed code at build time (Python `ast`), so it is exactly what ran.*", "",
        "## Curvature (analysis/measure/curvature.py)", "",
        code("analysis/measure/curvature.py", ["assert_no_hub_kernels", "hvp_selfcheck", "hvp", "rademacher",
                                               "hutchinson_trace_adaptive", "top_eigenvalue", "directional_curvature"]),
        "## θ₀ and c(u) measurement (tools/p16_curv.py)", "", code("tools/p16_curv.py", ["Theta0", "c_of"]),
        "## Predictor fits (analysis/phase16/predictor.py)", "",
        code("analysis/phase16/predictor.py", ["spearman", "loglog", "loss_delta", "kl_from_passk", "sft_points", "rl_points", "fits"]),
        "## Off-policy tables and sign test (analysis/phase16/offpolicy.py)", "",
        code("analysis/phase16/offpolicy.py", ["measured", "sft_matched", "sign_p", "main"]),
        "## R11 (analysis/phase16/decide16.py)", "", code("analysis/phase16/decide16.py", ["r11", "k16_jobs", "main"]),
        "## Final measurements (tools/p16_final_measure.py)", "", code("tools/p16_final_measure.py", ["norm_and_sha", "main"]),
        "## Probe and quantisation", "", code("tools/p16_probe.py", ["random_dirs", "main"]), code("tools/p16_quant.py", ["main"]),
        "## RL advantages incl. advantage_clip_min (rl/grpo.py)", "",
        code("rl/grpo.py", ["group_advantages", "clip_advantages", "policy_loss", "optimise"]),
        "## Part 2 readiness tool (tools/p16_p2.py)", "", code("tools/p16_p2.py", ["smoke", "dtype_probe", "train_rate", "curv"]),
        "## Cost sheet (analysis/phase16/cost.py)", "", code("analysis/phase16/cost.py", ["rates", "items"])]))
    hosts = {}
    for f in sorted(R16.glob("fm/*/*/fm.json")):
        h = json.loads(f.read_text()).get("host", "?")
        hosts[h if h.startswith("crl-") else "Azure ML node"] = hosts.get(h if h.startswith("crl-") else "Azure ML node", 0) + 1
    page("ab", "a12_spend_hardware", "12. Spend, hardware, checkpoints and invalidated results", "\n".join([
        "# 12. Spend, hardware, checkpoints and invalidated results", "",
        include("analysis/phase16/SPEND16.md", 2),
        "## Where the final measurements ran (fm.json host)", "",
        table(["host", "measurements"], sorted(hosts.items())),
        "## Results declared invalid (configs/phase16/invalid_results.json)", "",
        "```json", (ROOT / "configs/phase16/invalid_results.json").read_text().strip(), "```", "",
        section("docs/PHASE16.md", "Decision log", 2, "Decision-log summary (docs/PHASE16.md)")]))
    ab_threats(o)
    return start


def ab_threats(o):
    t = {(r["arm"], r["seed"], r["k"], r["negzero"]): r for r in o["table"]}
    ent = lambda k: [t[(a, s, k, False)].get("entropy_251_300") for a in "AB" for s in (0, 1, 2) if (a, s, k, False) in t]
    dfw = lambda k: [t[(a, s, k, False)].get("dfwe") for a in "AB" for s in (0, 1, 2) if (a, s, k, False) in t]
    kl16 = [t[(a, s, 16, False)].get("kl") for a in "AB" for s in (0, 1, 2) if (a, s, 16, False) in t]
    sl = o["slopes"]
    st, b16 = o["sign_test"], o["p12b_k16"]
    body = f"""# 13. Where the Part 1 readings could be wrong, and checks not yet run

*For the reviewer. Numbers here are formatted at build time from results/phase16/offpolicy/offpolicy.json and the
generated tables named; nothing is new.*

## P1.2 off-policy dose

1. **R11 only detects entropy collapse, not entropy blow-up.** Entropy mean over steps 251–300 (`steps.jsonl`):
   k = 2 {rng(ent(2), 3)}, k = 8 {rng(ent(8), 3)}, k = 16 {rng(ent(16), 3)} (A and B, seeds 0–2). Δ `val_fwe`: k = 8
   {rng(dfw(8), 3)}, k = 16 {rng(dfw(16), 3)} nats; `kl_exact` at k = 16 {rng(kl16, 3)}. R11 called all k = 16 runs
   "healthy" (its clauses: entropy < 0.005 and a pass@1 drop > 0.10, or non-finite steps). The k = 16 runs may be in a
   different regime (policy drift), so they may not measure the same "dose" as k ≤ 8 (figure on page 7).
2. **The pre-registered test is not significant.** {st['positive']}/{st['n']} pairs, one-sided p = {st['p_one_sided']:.3f};
   adding k = 16: {b16['sign_test_12']['positive']}/{b16['sign_test_12']['n']}, p = {b16['sign_test_12']['p_one_sided']:.3f}.
   The per-seed log–log slope difference B − A is {', '.join(f"{s['B_minus_A']:+.3f}" for s in sl if 'B_minus_A' in s)}
   (k ≤ 8): in relative terms B's forgetting rises *slower* with k than A's, while the absolute rises favour B > A on
   most pairs. Which scale the question should be read on is a judgment.
3. **Mixed measurement hardware.** k = 2/8 finals were measured on the A100 and on Azure ML T4 nodes; k = 16 on the
   VM T4s (A42.1, page 12's host table). G6's hardware effect on pass@1 was +0.001/−0.003.
4. **One RL LR (3e-5) for both arms** in P1.2; B's own R3 pick is 1e-5, so B at 3e-5 is further from its tuned LR.

## P1.1, P1.4, P1.5

5. **A38 (hub kernels).** The transformers default swapped in a SiLU kernel without double-backward, which silently
   corrupted one θ₀ HVP (`curv-s-D`) before the fix; the self-check now runs in every curvature process
   (invalid_results.json, page 12). Any curvature number computed before A38 and not in that list was re-checked by the
   record scan described in A38 (page 6) — a reviewer may want to re-run one θ₀ to confirm.
6. **Predictors are fitted across arms, LRs and algorithms pooled**; Spearman ρ across a pool dominated by LR (move
   size) can be high even if the curvature term adds little beyond ‖Δθ‖² (compare the P, Q_tr and norm2 rows of
   PREDICTOR.md's Δ table, page 6).
7. **P1.4 readings are "does not hold" in all six cells** (page 8): the shared-direction mechanism the prereg
   predicted is not supported; whether that weakens Paper A's story is for the reviewer.
8. **P1.5 measures int4 loss on the pre-fine-tuning models only**; no fine-tuned model was quantised.

## Part 2 (1.7B readiness)

9. **The 1.7B GRPO smoke on the Track S tasks had zero reward** (uninformative for learning; page 10), the GSM8K
   smoke's memory peak exceeded the acceptance bound, and the 1.7B training rate is a lower bound (micro-batch 1
   only). The cost sheet (COST.md) is built from these rates. See page 10's "Readiness findings".
10. **Precision.** At 360M the fp32 activations exceed fp16's range (page 10, dtype probe); the 1.7B run's fp16 headroom
    is small. bf16 vs fp16 for the matrix is a human decision.

## Checks a reviewer may want next

- Re-run P1.2 with an entropy-drift clause (or read forgetting at matched KL instead of matched k).
- Forgetting at matched `kl_exact` across SFT and RL (the data exist in the P1.2/P1.3 measurements).
- A fine-tuned-model quantisation check (P1.5 extension).
- A 1.7B GRPO smoke on a task with non-zero reward at step 0 (GSM8K ran at 1.7B; page 10).
"""
    page("ab", "a13_threats", "13. Where the Part 1 readings could be wrong, and checks not yet run", body)


# ── Pack C: Paper C (Part 3) ──────────────────────────────────────────────────────────────────────────────────────

def pc():
    return json.loads((R16 / "paperc/paperc.json").read_text())


def curve(run, key="pass1"):
    return {int(r["step"]): float(r[key]) for r in jl(Path(run) / "eval.jsonl") if r.get(key) is not None}


def lr_of(run):
    try:
        return json.loads((Path(run) / "config.json").read_text()).get("lr")
    except (OSError, json.JSONDecodeError):
        return None


def run_rows():
    sets = []
    for s in range(6):
        for a, r in PC.main_set_runs(s).items():
            sets.append(("main", s, a, r))
    for s in (0, 1, 2):
        for a, r in PC.x1_runs(s).items():
            sets.append(("X1", s, a, r))
    for s in range(6):
        sets.append(("D", s, "D", PC.d_runs(s)))
    rows = []
    for st, s, a, r in sets:
        c = curve(r)
        steps = jl(Path(r) / "steps.jsonl")
        ent = [x["entropy"] for x in steps if 1451 <= x["step"] <= 1500 and x.get("entropy") is not None]
        norm = steps[-1].get("update_norm") if steps else None
        cfg = {}
        try:
            cfg = json.loads((Path(r) / "config.json").read_text())
        except (OSError, json.JSONDecodeError):
            pass
        lane = "queue VM" if "phase16" in str(r) else "Phase 1.5"
        if (Path(r) / "lane.json").exists():
            lane = json.loads((Path(r) / "lane.json").read_text()).get("lane", lane)
        p8 = curve(r, "pass8")
        rows.append([f"`{Path(r).name}`", st, s, a, cfg.get("lr"), max(c) if c else None,
                     *[f3(c.get(b)) for b in (0, 300, 600, 900, 1200, 1500)], f3(p8.get(1500)),
                     f3(statistics.fmean(ent)) if ent else "—", f"{norm:.2f}" if norm else "—",
                     (cfg.get("run", {}).get("init_sha256") or "—")[:8], lane])
    return rows


def x1_replicates():
    """P3.0: each X1 run's step-300 pass@1 against its Phase 1 X1 run's (results/stage4/azure/rl-x1-*)."""
    out = []
    for s in (0, 1, 2):
        for a, r in PC.x1_runs(s).items():
            ref = ROOT / "results/stage4/azure" / Path(r).name.replace("rl-p16-x1-", "rl-x1-")
            c, c1 = curve(r), curve(ref)
            if 300 in c and 300 in c1:
                out.append([s, a, f3(c.get(0)), f3(c1.get(0)), f3(c[300]), f3(c1[300]), c[300] - c1[300]])
    return out


def c_pages():
    res = pc()
    p32, p33 = res["p32"], res["p33"]
    body = f"""# Phase 1.6 review pack — Paper C (Part 3)

*Built {time.strftime('%Y-%m-%d %H:%M')} IST by {link('tools/build_review16.py')} from the committed results. Every
number comes from a committed log through a committed script; when a page and a generated table disagree, the table
is right. Papers A and B have their own pack (main page).*

## What this pack is for

Paper C asks whether skipping the LR cooldown before RL changes what on-policy RL (Dr. GRPO) can reach: is the
cooled-down B's early lead a head start that the others catch up with, a lasting advantage, or a handicap on harder
tasks? The author's working title in PAPERC.md ("cooldown is a head start, not a handicap") is a reading, not a
result; a reviewer should check it against the pages below. The last page lists where the reading could be wrong.

## Arms and runs

Track N, 81M, six pretraining seeds. **A** no cooldown (RL LR 3e-5), **B** LR cooldown (1e-5), **C** constant LR
(3e-5 on the main set; 1e-5 on X1), **D** the average of C's snapshots (3e-5). Main task set: the Phase 1 arithmetic and
sorting tasks; **X1** = a harder set (mul size 5 + sort size 10). Runs are 1,500 steps in 300-step segments (R1 in
lockstep). 512 held-out problems, 8 samples at T = 1, every 25 steps.

## The generated readings (PAPERC.md)

- P3.1 seeds with all three arms: {res['p31']['seeds']}; P3.2 X1 seeds: {p32['seeds']}; P3.3 D seeds: {p33['seeds']}.
- **P3.2 reading (pre-registered words): B's lead at 300 {p32['reading']}.**
- **P3.3:** D saturated at step {p33['saturation_step']}; D − B TOST there: {p33['tost_D_minus_B']['outcome']}.

{section('analysis/phase16/PAPERC.md', 'P3.1', 3, 'P3.1 six-seed gaps (PAPERC.md)')}
{fig('c01_main_set_pass1')}
{fig('c05_x1_gaps')}
## Where everything is

{REPO_MAP}
- Paper C tables: {link('analysis/phase16/PAPERC.md')} ({link('analysis/phase16/paperc.py')}); X1 runs
  {link('results/phase16/x1/')}, D runs {link('results/phase16/d/')}, P3.1 A runs {link('results/phase16/c/')},
  P3.4 measurements {link('results/phase16/fm/')} (`p16-fm-p34-*`), X1 pre-RL pass@64 {link('results/phase16/x1prerl/')}.

## Pages

{{PAGE_LIST}}
"""
    start = ("c00_start_here", "Phase 1.6 review pack — Paper C (Part 3)", body)
    page("c", "c01_design", "1. Design, rules and the amendments that changed Part 3 (verbatim)", "\n".join([
        "# 1. Design, rules and the amendments that changed Part 3 (verbatim)", "",
        f"*Verbatim from {link('configs/phase16/PREREG.md')} and {link('configs/phase15/PREREG.md')} (R1, R2, R5).*", "",
        verbatim("configs/phase16/PREREG.md", r"^## Part 3 ", r"^## Money"),
        "## R1, R2 and R5 (Phase 1.5 PREREG, verbatim)", "",
        verbatim("configs/phase15/PREREG.md", r"^## R1 ", r"^## R3 ", 3),
        verbatim("configs/phase15/PREREG.md", r"^## R5 ", r"^## R6 ", 3),
        "## R14 — lane arbitration (Phase 1.6 PREREG)", "",
        "\n".join(l for l in lines_between("configs/phase16/PREREG.md", r"^\*\*R14", r"^## Part 1 ")), "",
        "## Amendments that changed Part 3 (verbatim)", "", amendments(["A34", "A35", "A36", "A39", "A40", "A41", "A42"])]))
    page("c", "c02_p31_main_set", "2. P3.1 main task set: six-seed gaps at 300 and 1,500", "\n".join([
        "# 2. P3.1 — main task set, six seeds", "", section("analysis/phase16/PAPERC.md", "P3.1", 2),
        fig("c01_main_set_pass1"), fig("c02_main_set_gaps"), fig("c03_main_set_per_seed"), fig("c10_main_set_dynamics")]))
    pre = []
    for s in (0, 1, 2):
        for a in "ABC":
            f = next(iter(R16.glob(f"x1prerl/*/n-s{s}-{a}/passk_after.json")), None)
            if f:
                d = json.loads(f.read_text())
                bt = d.get("by_task", {})
                pre.append([s, a, f3(d["overall"].get("pass1")), f3(d["overall"].get("pass8")), f3(d["overall"].get("pass64")),
                            *[f3(bt.get(t, {}).get("pass64")) for t in sorted(bt)], d.get("weights_sha256")])
    tasks = sorted(json.loads(next(iter(R16.glob("x1prerl/*/n-s0-A/passk_after.json"))).read_text()).get("by_task", {}))
    page("c", "c03_p32_x1", "3. P3.2 harder set X1: gap curves and the pre-registered reading", "\n".join([
        "# 3. P3.2 — X1 (harder set), seeds 0–2", "", section("analysis/phase16/PAPERC.md", "P3.2", 2),
        fig("c04_x1_pass1"), fig("c05_x1_gaps"), fig("c12_x1_per_seed"), fig("c06_x1_by_task"), fig("c11_x1_prerl_headroom"),
        "## Pre-RL pass@k on X1 (R2's input; 64 samples × 512 problems, T = 1)", "",
        table(["seed", "arm", "pass@1", "pass@8", "pass@64", *[f"pass@64 {t}" for t in tasks], "weights sha256"], pre),
        f"*From `results/phase16/x1prerl/p16-x1prerl/n-s<seed>-<arm>/passk_after.json` ({link('tools/p16_prerl_x1.py')}, Azure ML "
        "lane aml16-x1). Seven of the nine files were recovered from the lane's blob folder on 2027-01-01 (A42 (3)).*", "",
        "## Step-300 re-execution against Phase 1's X1 run (P3.0 replicate, exploratory)", "",
        table(["seed", "arm", "pass@1 step 0 (1.6)", "step 0 (Phase 1)", "step 300 (1.6)", "step 300 (Phase 1)", "difference"],
              [r[:-1] + [f"{r[-1]:+.4f}"] for r in x1_replicates()]),
        "*Phase 1 runs: `results/stage4/azure/rl-x1-*` (same seed, LR, task config, init sha256). The Phase 1.6 runs were "
        "re-executed from step 0 (P3.0), so steps 0–300 are replicates of Phase 1's.*", ""]))
    dr = []
    for s in range(6):
        cd, cb = curve(PC.d_runs(s)), curve(PC.b_runs(s))
        dr.append([s, *[s3(cd[b] - cb[b]) if b in cd and b in cb else "—" for b in (0,) + PC.BOUNDARIES]])
    mrow = ["mean"] + [mean_sd([curve(PC.d_runs(s)).get(b, None) - curve(PC.b_runs(s)).get(b, 0)
                                if b in curve(PC.d_runs(s)) and b in curve(PC.b_runs(s)) else None for s in range(6)])
                       for b in (0,) + PC.BOUNDARIES]
    page("c", "c04_p33_d", "4. P3.3 D (merge of C) against B: saturation and TOST", "\n".join([
        "# 4. P3.3 — D against B, six seeds", "", section("analysis/phase16/PAPERC.md", "P3.3", 2), fig("c07_d_vs_b"),
        "## D − B pass@1 per seed at step 0 and every boundary", "",
        table(["seed", *[f"step {b}" for b in (0,) + PC.BOUNDARIES]], dr + [mrow]),
        "*Formatted here from each run's eval.jsonl (D: results/phase16/d; B: the main set's B). The TOST is read at R1's "
        "saturation step only (pre-registered); later steps are descriptive.*", ""]))
    page("c", "c05_p34_300_vs_1500", "5. P3.4 the same runs at step 300 and 1,500", "\n".join([
        "# 5. P3.4 — step 300 vs 1,500 (same runs, same tools)", "", fig("c08_p34_300_vs_1500"),
        fig("c09_p34_forgetting_vs_move"), section("analysis/phase16/PAPERC.md", "P3.4", 2)]))
    page("c", "c06_runs", "6. Every Part 3 run (main set, X1, D)", "\n".join([
        "# 6. Every Part 3 run", "",
        "*One row per run: pass@1 at step 0 and at every R1 boundary, pass@8 at 1,500, entropy mean over steps 1451–1500, "
        "final ‖Δθ‖, the first 8 hex digits of `run.init_sha256` and where the run (or its last segment) ran. Formatted "
        "from each run's config.json / eval.jsonl / steps.jsonl / lane.json.*", "",
        table(["run", "set", "seed", "arm", "LR", "last step", "p@1 0", "300", "600", "900", "1200", "1500", "p@8 1500",
               "entropy 1451–1500", "‖Δθ‖", "init sha", "lane"], run_rows())]))
    n, L = decision_entries(lambda e: e["rule"] == "R14")
    page("c", "c07_decisions", "7. Decision log: R14 lane arbitration; where R1 and R2 are applied", "\n".join([
        "# 7. Decision log for Part 3", "",
        f"*R1 and R2 for Part 3 are applied by {link('analysis/phase16/paperc.py')} from the logs each time it runs (pages 2–4); "
        f"they are not appended to decisions.jsonl. The {n} R14 entries (a Part 3 job held because Part 1 or 2 took the "
        "lane) are below, verbatim.*", "", L]))
    page("c", "c08_code", "8. Code: how each Paper C number is produced", "\n".join([
        "# 8. Code: how each Paper C number is produced", "",
        "*Copied from the committed code at build time (Python `ast`).*", "",
        "## Paper C tables (analysis/phase16/paperc.py)", "",
        code("analysis/phase16/paperc.py", ["paired_t", "r1_series", "p31", "p32", "x1_init_check", "p33", "p34"]),
        "## R1, R2, R5 (analysis/phase15/decide.py)", "", code("analysis/phase15/decide.py", ["r1", "r2", "r5", "seed_mean"]),
        "## RL (rl/grpo.py)", "", code("rl/grpo.py", ["group_advantages", "policy_loss", "optimise", "evaluate"]),
        "## Final measurements (tools/p16_final_measure.py)", "", code("tools/p16_final_measure.py", ["norm_and_sha", "main"])]))
    c_threats(res)
    return start


def c_threats(res):
    rows = res["p34"]["rows"]
    norm = lambda a, st: [r["norm"] for r in rows if r["step"] == st and r["run"].split("-n-s")[1].split("-")[1] == a]
    pre = {}
    for s in (0, 1, 2):
        for a in "ABC":
            f = next(iter(R16.glob(f"x1prerl/*/n-s{s}-{a}/passk_after.json")), None)
            if f:
                pre.setdefault(a, []).append(json.loads(f.read_text())["overall"]["pass64"])
    gain = {a: [curve(PC.x1_runs(s)[a]).get(1500, 0) - curve(PC.x1_runs(s)[a]).get(0, 0) for s in (0, 1, 2)] for a in "ABC"}
    p31 = res["p31"]["at"]
    c1500 = p31["1500"] if "1500" in p31 else p31[1500]
    x1 = res["p32"]["curves"]
    x15 = x1["1500"] if "1500" in x1 else x1[1500]
    d15 = [curve(PC.d_runs(s)).get(1500) - curve(PC.b_runs(s)).get(1500) for s in range(6)
           if 1500 in curve(PC.d_runs(s)) and 1500 in curve(PC.b_runs(s))]
    last = {a: [curve(PC.main_set_runs(s)[a]).get(1500) for s in range(6)] for a in "ABC"}
    ent_main = []
    for s_ in range(6):
        for r_ in PC.main_set_runs(s_).values():
            e_ = [x["entropy"] for x in jl(Path(r_) / "steps.jsonl") if 1451 <= x["step"] <= 1500 and x.get("entropy") is not None]
            if e_:
                ent_main.append(statistics.fmean(e_))
    rep = x1_replicates()
    rep_max = max(abs(r[-1]) for r in rep) if rep else float("nan")
    segs = [json.loads((Path(PC.x1_runs(s)[a]) / "segment.json").read_text()).get("segments") for s in (0, 1, 2) for a in "ABC"]
    seg_rng = f"{min(segs)}–{max(segs)}"
    body = f"""# 9. Where the Paper C reading could be wrong, and checks not yet run

*For the reviewer. Numbers here are formatted at build time from results/phase16/paperc/paperc.json, the runs'
eval.jsonl and the X1 pre-RL files; nothing is new.*

## A. Comparisons mix the arm with the RL learning rate

1. **Each arm runs at its own R3-picked LR** (main set: A 3e-5, B 1e-5, C 3e-5; X1: A 3e-5, B 1e-5, C 1e-5). So B − A and
   B − C compare arm *and* LR. At step 1,500 B has moved ‖Δθ‖ {rng(norm('B', 1500))} against A {rng(norm('A', 1500))}
   and C {rng(norm('C', 1500))} (P3.4). "B keeps a lead" and "B learns less per step" cannot be separated without B
   at 3e-5 (or A and C at 1e-5) run to 1,500.

## B. Ceiling and saturation

2. **The main set is near its ceiling.** Step-1,500 pass@1: A {rng(last['A'], 3)}, B {rng(last['B'], 3)}, C
   {rng(last['C'], 3)}; pass@64 at 1,500 is ≥ {min(r['pass64'] for r in rows if r['step'] == 1500):.3f} for every
   measured run (P3.4 table); rollout entropy over steps 1451–1500 is {rng(ent_main, 3)} (page 6), i.e.
   near-deterministic policies. R1 still says "not saturated at the cap" for both sets, so the gaps at 1,500 are not end
   states.
3. **P3.1 at 1,500:** B − A {c1500['B-A']['mean']:+.3f} ({c1500['B-A']['positive']}/{c1500['B-A']['n']} > 0), B − C
   {c1500['B-C']['mean']:+.3f} ({c1500['B-C']['positive']}/{c1500['B-C']['n']} > 0): C has caught up with B; A has not
   (C − A {c1500['C-A']['mean']:+.3f}). Whether A's deficit is "no cooldown" or "the 0.8B-token checkpoint saw 20% fewer
   tokens" is not separable here (A is the branch point, B and C both trained 0.2B tokens more).

## C. X1 (the harder set)

4. **Headroom differs by arm.** Pre-RL pass@64 on X1: A {rng(pre.get('A', []), 3)}, B {rng(pre.get('B', []), 3)}, C
   {rng(pre.get('C', []), 3)}. B starts close to its pass@64 ceiling; its pass@1 gain from step 0 to 1,500 is
   {rng(gain['B'], 3)} against A {rng(gain['A'], 3)} and C {rng(gain['C'], 3)}. B's X1 lead may be what it knew before RL,
   not what RL taught it.
5. **Three seeds.** X1 B − A at 1,500: {x15['B-A']['mean']:+.3f}, 95% CI [{x15['B-A']['ci95'][0]:+.3f},
   {x15['B-A']['ci95'][1]:+.3f}] ({x15['B-A']['positive']}/3 > 0); B − C {x15['B-C']['mean']:+.3f}, CI
   [{x15['B-C']['ci95'][0]:+.3f}, {x15['B-C']['ci95'][1]:+.3f}]. The pre-registered reading ("unsaturated at the cap")
   does not say whether the gap would close.
6. **Segments on mixed hardware (P3.0, A39–A41).** Each X1 run was re-executed from step 0 and ran in
   {seg_rng} segments (preemptions, moves) across Colab, Azure ML nodes and the queue's VMs (one moved from an A100 slot
   to a T4 mid-run); page 6 lists the lane of the last segment. `init_sha256` matches Phase 1's X1 run on 9/9. The
   step-300 re-execution against Phase 1's own X1 run differs by up to {rep_max:.3f} pass@1 (page 3's replicate table),
   which is the scale of run-to-run noise to compare the X1 gaps with.

## D. D against B

7. **The TOST is read at D's saturation step (600)**, as pre-registered. Later, D − B is positive on most seeds: at
   1,500, {sum(1 for x in d15 if x > 0)}/{len(d15)} seeds > 0, mean {statistics.fmean(d15):+.4f} (page 4's table, descriptive).
   Whether "D ≈ B" should be read at 600 or at the cap is a judgment.

## E. Measurement

8. **R2 (collapse) only looks for entropy collapse**; no run collapsed (0 of the R2 applications), but entropy
   blow-up is not checked (see the Papers A/B pack, P1.2).
9. **pass@1 uses 8 samples on 512 problems every 25 steps**; the per-step curves (page 2) show the eval-to-eval noise
   a reviewer should compare the gaps with.
10. **P3.4:** `rl-p15-w3c-n-s2-C-lr3e-5` has no step-1,500 checkpoint, so C at 1,500 has five seeds.

## F. Checks a reviewer may want next

- B at RL LR 3e-5 (and A, C at 1e-5) to 1,500 on the main set and X1 — separates LR from arm (item 1).
- X1 beyond 1,500 steps, or more X1 seeds (items 4–5).
- A token-matched A (A trained 0.2B more tokens at its stable LR) — separates "no cooldown" from "fewer tokens" (item 3).
- Forgetting of the X1 finals (their checkpoints are on the Hub once the copy finishes).
"""
    page("c", "c09_threats", "9. Where the Paper C reading could be wrong, and checks not yet run", body)


def finish(pack, start):
    slug, title, body = start
    page(pack, slug, title, body)
    st = PAGES[pack].pop()
    PAGES[pack].insert(0, st)
    lst = "\n".join(f"- **{p['title']}** — {link(p['file'], 'markdown on GitHub')}" for p in PAGES[pack][1:])
    f0 = OUT / pack / f"{slug}.md"
    f0.write_text(f0.read_text().replace("{PAGE_LIST}", lst))
    (OUT / pack / "pages.json").write_text(json.dumps(PAGES[pack], indent=1, ensure_ascii=False) + "\n")
    print(f"{pack}: {len(PAGES[pack])} pages -> {(OUT / pack).relative_to(ROOT)}")


def main():
    finish("ab", ab_pages())
    finish("c", c_pages())


if __name__ == "__main__":
    main()
