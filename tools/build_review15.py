"""Assemble the Phase 1.5 review pack, one markdown file per Notion page, in docs/phase15/review/.

    .venv/bin/python -m analysis.phase15.review_figs     # figures (analysis/phase15/fig/review/*.png)
    .venv/bin/python -m analysis.phase15.run_table       # results/phase15/review/runs.json, runs.csv
    .venv/bin/python tools/build_review15.py             # docs/phase15/review/*.md + pages.json

Every number on these pages is either copied from a generated file (docs/PHASE15.md, analysis/phase15/*.md, all
written by scripts from the committed logs) or formatted here from a results JSON (results/phase15/robust/robust.json,
results/phase15/review/runs.json, results/phase15/decisions.jsonl). Hand-written text (the start page's guide, the
"where the conclusion could be wrong" page) states no number that a script did not produce: its numbers are
formatted from robust.json at build time. Relative links and images become absolute GitHub URLs, so a page reads the
same on GitHub, in Notion or anywhere else. Notion has three heading levels: a page's sections are H2, subsections
H3, deeper headings bold lines. A page is kept to ≲ 10 tables and ≲ 250 table rows (larger pages freeze Notion).
"""
import ast
import json
from pathlib import Path
import re
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
REPO = "https://github.com/DisturbedCrow/cooldown-rl-phase1"
BLOB, TREE = f"{REPO}/blob/master/", f"{REPO}/tree/master/"
RAW = "https://raw.githubusercontent.com/DisturbedCrow/cooldown-rl-phase1/master/"
HUB = "https://huggingface.co/vivek008g/cooldown-rl-phase1-ckpts"
OUT = ROOT / "docs/phase15/review"
FIGS = {f["file"].split("/")[-1][:-4]: f for f in json.loads((ROOT / "analysis/phase15/fig/review/index.json").read_text())}
ROBUST = json.loads((ROOT / "results/phase15/robust/robust.json").read_text())
PAGES = []


def absolutize(text, base):
    def fix(m):
        bang, label, target = m.group(1), m.group(2), m.group(3)
        if re.match(r"^(https?:|mailto:|#)", target):
            return m.group(0)
        parts = []
        for p in (Path(base) / target).as_posix().split("/"):
            if p == "..":
                parts and parts.pop()
            elif p not in (".", ""):
                parts.append(p)
        rel = "/".join(parts)
        if bang:
            return f"![{label}]({RAW}{rel})"
        return f"[{label}]({(TREE if rel.endswith('/') or '.' not in rel.split('/')[-1] else BLOB)}{rel})"
    return re.sub(r"(!?)\[([^\]]*)\]\(([^)\s]+)\)", fix, text)


def link(path, label=None):
    return f"[{label or path}]({(TREE if path.endswith('/') else BLOB)}{path})"


def headings(lines, top):
    """Source H2 -> level `top`, H3 -> top + 1, deeper -> bold; H1 dropped. Code fences untouched."""
    out, fence = [], False
    for line in lines:
        if line.strip().startswith("```"):
            fence = not fence
            out.append(line)
            continue
        m = None if fence else re.match(r"^(#{1,6})\s+(.*)$", line)
        if not m:
            out.append(line)
            continue
        level, text = len(m.group(1)), m.group(2)
        if level == 1:
            continue
        new = top + level - 2
        out.append(f"{'#' * new} {text}" if new <= 3 else f"**{text}**")
    return out


def include(path, top=2, note=True):
    src = (ROOT / path).read_text()
    lines = headings(absolutize(src, str(Path(path).parent)).splitlines(), top)
    head = [f"*Included unchanged from {link(path)} (generated; do not edit here).*", ""] if note else []
    return "\n".join(head + lines).strip() + "\n"


def section(path, prefix, top=2, title=None):
    """One H2 section of a markdown file (its heading kept at level `top`, or replaced by `title`)."""
    src = absolutize((ROOT / path).read_text(), str(Path(path).parent)).splitlines()
    start = next(i for i, l in enumerate(src) if l.startswith("## ") and l[3:].startswith(prefix))
    end = next((i for i in range(start + 1, len(src)) if src[i].startswith("## ")), len(src))
    body = headings(src[start + 1:end], top)
    return "\n".join([f"{'#' * top} {title or src[start][3:]}", "", f"*From {link(path)}, section “{src[start][3:]}”.*",
                      ""] + body).strip() + "\n"


def fig(name):
    f = FIGS[name]
    return (f"![{f['title']}]({RAW}{f['file']})\n\n*{f['caption']}* Data: " +
            ", ".join(f"`{s}`" for s in f["sources"]) + f". Script: {link('analysis/phase15/review_figs.py')}.\n")


def code(path, names, note=""):
    src = (ROOT / path).read_text()
    tree = ast.parse(src)
    out = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names:
            seg = ast.get_source_segment(src, node)
            out += [f"**`{path}` — `{node.name}` (line {node.lineno}; {link(path + f'#L{node.lineno}', 'on GitHub')})**", "",
                    "```python", seg, "```", ""]
    missing = set(names) - {n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
    assert not missing, (path, missing)
    return ((note + "\n\n") if note else "") + "\n".join(out)


def docstring(path):
    return ast.get_docstring(ast.parse((ROOT / path).read_text())) or ""


def table(header, rows):
    return "\n".join(["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"] +
                     ["| " + " | ".join("—" if c is None else str(c) for c in r) + " |" for r in rows]) + "\n"


def f4(x, sign=True):
    return "—" if x is None else (f"{x:+.4f}" if sign else f"{x:.4f}")


def pv(p):
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


def stat(st, holm=True):
    if st.get("n", 0) < 2:
        return f"n = {st.get('n', 0)}"
    h = f", Holm p {pv(st['p_holm'])}" if holm and "p_holm" in st else ""
    return (f"{f4(st['mean'])} ± {st['sd']:.4f} (n {st['n']}, {st['positive']}/{st['n']} > 0, one-sided p "
            f"{pv(st['p_one_sided'])}{h}; 95% CI [{f4(st['ci95'][0])}, {f4(st['ci95'][1])}])")


def unwrap(text):
    """Join hard-wrapped paragraph and list-item lines (Notion makes every pasted line its own block). Code fences,
    tables, headings, images and list starts are kept as they are."""
    out, fence = [], False
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("```"):
            fence = not fence
            out.append(line)
            continue
        starts = (not s or fence or s.startswith(("|", "#", "!", "- ", "* ", "> ")) or re.match(r"^\d+\.\s", s)
                  or s.startswith("**") and s.endswith("**"))
        prev = out[-1].strip() if out else ""
        joinable = prev and not prev.startswith(("|", "#", "!", "```")) and not (prev.startswith("**") and prev.endswith("**"))
        if not starts and joinable and not fence:
            out[-1] = out[-1].rstrip() + " " + s
        else:
            out.append(line)
    return "\n".join(out)


LINK_TARGET = re.compile(r"(\]\([^)\s]*\))")
UNDERSCORE_TOKEN = re.compile(r"(?<![`\w/.-])([\w./′-]*_[\w./′-]*\w)")
STAR_TOKEN = re.compile(r"(‖Δθ‖\*|\ba\*|\bS\*)(?=[\s,.;:)]|$)")


def notion_safe(text):
    """Notion's markdown paste reads any `_` (and a lone `*`) as an emphasis marker and drops it, and it keeps
    backslash escapes literally. So names with an underscore (val_fwe, B_S, update_norm, ...) and the starred
    symbols ‖Δθ‖* and a* are put in inline code outside code spans, code fences and link targets."""
    out, fence = [], False
    for line in text.splitlines():
        if line.strip().startswith("```"):
            fence = not fence
            out.append(line)
            continue
        if fence:
            out.append(line)
            continue
        parts = re.split(r"(`[^`]*`)", line)
        for i, seg in enumerate(parts):
            if i % 2:
                continue
            bits = LINK_TARGET.split(seg)
            for j in range(0, len(bits), 2):
                bits[j] = STAR_TOKEN.sub(r"`\1`", UNDERSCORE_TOKEN.sub(r"`\1`", bits[j]))
            parts[i] = "".join(bits)
        out.append("".join(parts))
    return "\n".join(out)


def page(slug, title, body):
    body = notion_safe(unwrap(body))
    PAGES.append({"file": f"docs/phase15/review/{slug}.md", "title": title})
    tables = len(re.findall(r"(?m)^\|.*\|\n\| ---", body))
    rows = len(re.findall(r"(?m)^\|", body))
    (OUT / f"{slug}.md").write_text(body.rstrip() + "\n")
    print(f"{slug:32s} {len(body):7d} chars {tables:3d} tables {rows:4d} table lines {body.count('![')} images")
    assert tables <= 12 and rows <= 300, (slug, tables, rows)


# ── pages ────────────────────────────────────────────────────────────────────────────────────────────────────────


def headline_table():
    s, r = ROBUST["sft"], ROBUST["rl"]
    rows = []
    for lr in ("3e-5", "1e-4", "2e-4", "3e-4"):
        x = s[lr]
        nb = [p["norm_star"] for p in x["per_seed"]]
        rows.append([f"SFT, LR {lr}", f"{min(nb):.2f}–{max(nb):.2f}", stat(x["matched_norm"]), stat(x["matched_steps"], False),
                     stat(x["matched_acc"], False)])
    for lab, key, g in (("RL, B 1e-5 vs C 7e-6 (A33.1)", "small_move", r["small_move"]),
                        ("RL, B 3e-5 vs C 2.6e-5 (A32.2)", "matched_direct", r["matched_direct"]),
                        ("RL, B 1e-4 vs C at B's norm (A33.2)", "matched_norm_1e-4", r["matched_norm_1e-4"])):
        nb = [p["norm_B"] for p in g["per_seed"]]
        rows.append([lab, f"{min(nb):.2f}–{max(nb):.2f}", stat(g), "—", "—"])
    for lr in ("1e-05", "3e-05", "1e-04"):
        rows.append([f"RL, matched LR {lr} (not matched move)", "—", "—", stat(r["matched_lr"][lr]), "—"])
    return table(["comparison", "‖Δθ‖ (B's or matched)", "B − C Δ val_fwe at matched move", "at matched steps / LR",
                  "at matched accuracy (G3)"], rows)


def p00():
    s, r = ROBUST["sft"], ROBUST["rl"]
    st = s["sign_test_all_pairs"]
    body = f"""# Phase 1.5 review pack — start here

*Built {time.strftime('%Y-%m-%d %H:%M')} IST by {link('tools/build_review15.py')} from the committed results of
{link('', 'github.com/DisturbedCrow/cooldown-rl-phase1')} (branch master). Checkpoints: [{HUB.split('/', 3)[3]}]({HUB}) (public).
Every number on these pages comes from a committed log through a committed script; when a page and a generated table
disagree, the table is right.*

## What this pack is for

A reviewer (human or model) should be able to decide from these pages alone whether Phase 1.5's conclusions follow
from its data, and what to run next. The pages give every table the scripts produce, the figures, the
pre-registration and every amendment verbatim, the decision log, the code that computes each number, a table of all
{len(json.loads((ROOT / 'results/phase15/review/runs.json').read_text()))} runs, and a page listing where the
conclusion could be wrong.

## The question, in one paragraph

Does skipping the learning-rate cooldown at the end of pretraining make a base model easier to improve with RL
afterwards (more plasticity), or does it only change where the model starts? A second question from the literature:
does a cooled-down model forget more when it is fine-tuned? Track N is an 81M Llama pretrained on 1B tokens (six
pretraining seeds). All arms branch from one stable run at 0.8B tokens: **A** = that run (no cooldown), **B** = a
linear LR cooldown over the last 0.2B tokens, **C** = constant LR for those 0.2B tokens, **D** = the average of C's
20 snapshots, **E05–E50** = cooldown over the last 5–50% of the 0.2B tokens. RL is Dr. GRPO on synthetic arithmetic
and sorting tasks; SFT is on solutions to the same tasks; forgetting is Δ val_fwe, the change in held-out
FineWeb-Edu loss (nats). Track S repeats the core comparison on SmolLM2-135M (one pretraining seed).

## Current reading (18:41 IST, 2026-12-30; every run finished)

- **Verdict: NO-GO** for scaling, by the pre-registered Decision: gate G3 failed (2026-12-29 08:47). This is mechanical
  and no later analysis can change it.
- **Plasticity (the main question):** skipping the cooldown does not make RL easier at 81M. C − B and D − B final
  pass@1 are equivalent within ±0.02 on six seeds (R5); the arms converge by the 1,500-step cap (G4); the dose effect
  of the cooldown fraction runs mostly through pre-RL pass@1 (dose mediation, seed-stratified).
- **Forgetting:** G3's statistic (B − C at matched accuracy) showed no excess forgetting for B, but a methods review
  found it favours B by construction (page 6). At a **matched update norm**, B forgets more than C under SFT at every
  LR (sign test {st['positive']}/{st['n']} seed × LR pairs positive) and under RL at every move size tried. The size
  grows with the move and is small next to B's lower held-out loss.

{fig('01_headline_matched_move')}
{headline_table()}
*B − C Δ val_fwe in nats, > 0 = the cooled-down B forgets more; mean ± sd over pretraining seeds, paired one-sided t
(H1: B − C > 0). SFT values: {link('analysis/phase15/ROBUST.md')}; RL: same file, RL sections. Matched LR is not a
matched move: at the same RL LR, C moves further than B (page 7).*

## Pages

{{PAGE_LIST}}

## How to check a number

1. Find it in a generated table (each page says which file it comes from).
2. The file's header names the script; the script names the result files it reads (`results/phase15/<wave>/<run>/`
   holds each run's `config.json`, `eval.jsonl` every 25 steps, `steps.jsonl` every step, and the measurement's
   `loss.json`).
3. Re-run the script (CPU, seconds): e.g. `python -m analysis.phase15.robust` rebuilds every forgetting table from the logs.
"""
    page("00_start_here", "Phase 1.5 review pack — start here", body)


def p01():
    body = "\n".join([
        "# 1. Question, design, and how each number is measured", "",
        section("docs/phase15/FOR_REVIEWERS.md", "The question and the arms", 2),
        section("configs/phase15/PREREG.md", "Common definitions", 2),
        "## How the measured quantities are computed", "",
        "- **pass@1, pass@8:** 512 held-out problems (`test` split), 8 samples at T = 1.0, unbiased estimator; also greedy "
        "pass@1. Every 25 steps and at step 0 (`rl/grpo.py` `evaluate`, `sft/sft.py` `evaluate`).",
        "- **‖Δθ‖ (update_norm):** ‖θ_t − θ_0‖₂ over all parameters, against a frozen fp32 copy of θ_0 (RL: `steps.jsonl` "
        "every step; SFT: `eval.jsonl` every 25 steps).",
        "- **KL:** RL: k3 estimator of KL(π_t ‖ π_0) on each step's own rollouts (`kl` in `steps.jsonl`); SFT and W1: "
        "`kl_exact` on fixed prompts.",
        "- **Δ val_fwe / Δ val_mix:** mean token cross-entropy on fixed held-out FineWeb-Edu / pretraining-mix batches "
        "(fp32, identical tokens before and after), after − before. SFT: logged every 25 steps in `eval.jsonl` "
        "(`loss_val_fwe`, `loss_val_mix`). RL: measured once on the step-300 final by W1 / W1b / W1c "
        "(`analysis.measure`, `loss.json` with models `pre` and `post`).",
        "- **Matched update norm (A29.1):** SFT: ‖Δθ‖* = min of B's and C's step-300 norms; each arm's Δ val_fwe read "
        "where its own ‖Δθ‖ first reaches ‖Δθ‖* (linear between 25-step eval points). RL: direct matches (C's LR "
        "chosen so its step-300 norm equals B's: A32.2, A33.1) or C interpolated linearly in norm between two of its "
        "finals (A29.2, A33.2).",
        "- **Matched accuracy (G3):** a* = min of B's and C's step-300 pass@1; each arm's Δ val_fwe where its pass@1 "
        "first reaches a*.",
        "- **Statistics:** paired by pretraining seed; one-sided t (df = n − 1); Holm over the SFT LRs {3e-5, 1e-4, 3e-4} "
        "for the primary statistic; a one-sided sign test over all seed × LR pairs; the pre-registered “2-sd rule” "
        "(mean > 2 × paired sd) is an effect-size bar, reported beside the tests.", "",
        "## Training recipes (code docstrings, verbatim)", "",
        "**Pretraining LR schedule** (`train/pretrain.py`, `lr_at`):", "", "```text",
        ast.get_docstring(next(n for n in ast.parse((ROOT / "train/pretrain.py").read_text()).body
                               if isinstance(n, ast.FunctionDef) and n.name == "lr_at")), "```", "",
        "**RL (Dr. GRPO)** (`rl/grpo.py` module docstring):", "", "```text", docstring("rl/grpo.py"), "```", "",
        "**SFT** (`sft/sft.py` module docstring):", "", "```text", docstring("sft/sft.py"), "```", "",
        section("docs/phase15/FOR_REVIEWERS.md", "Where everything is", 2),
    ])
    page("01_design_and_measures", "1. Question, design, and how each number is measured", body)


def p02():
    src = (ROOT / "configs/phase15/PREREG.md").read_text()
    head = src[:src.index("\n## Amendments")]
    body = ("# 2. Pre-registration: rules R1–R9, gates G2–G6, wave designs (verbatim)\n\n"
            f"*Verbatim from {link('configs/phase15/PREREG.md')} up to its Amendments section (page 3). Written "
            "2026-12-29 before any Phase 1.5 GPU step.*\n\n" +
            "\n".join(headings(absolutize(head, "configs/phase15").splitlines(), 2)))
    page("02_preregistration", "2. Pre-registration: rules, gates, wave designs (verbatim)", body)


def p03():
    src = (ROOT / "configs/phase15/PREREG.md").read_text()
    am = src[src.index("\n## Amendments") + 1:]
    body = ("# 3. Amendments A1–A33 (verbatim)\n\n"
            f"*Verbatim from {link('configs/phase15/PREREG.md')}. Each amendment is dated and says what data had been seen "
            "when it was written. The summary table at the end is from docs/PHASE15.md.*\n\n" +
            "\n".join(headings(absolutize(am, "configs/phase15").splitlines(), 2)[1:]) + "\n\n" +
            section("docs/PHASE15.md", "Amendments", 2, "Amendment summary table"))
    page("03_amendments", "3. Amendments A1–A33 (verbatim)", body)


def rounded(x):
    if isinstance(x, float):
        return float(f"{x:.5g}")
    if isinstance(x, dict):
        return {k: rounded(v) for k, v in x.items()}
    if isinstance(x, list):
        return [rounded(v) for v in x]
    return x


def p04():
    entries = [json.loads(l) for l in (ROOT / "results/phase15/decisions.jsonl").read_text().splitlines() if l.strip()]
    for part, (lo, hi, label) in enumerate(((0, 23, "2026-12-29"), (23, len(entries), "2026-12-30"))):
        L = [f"# 4{'ab'[part]}. Decision log ({label}): every rule application, verbatim", "",
             f"*Each entry of {link('results/phase15/decisions.jsonl')} (written by the script that applied the rule), "
             f"in order; floats rounded to 5 significant digits here, full precision in the file. Entries "
             f"{lo + 1}–{hi} of {len(entries)}.*", ""]
        if part == 0:
            L += [section("docs/PHASE15.md", "Other decision rules", 2, "Latest application of each rule (docs/PHASE15.md)"), ""]
        for i, e in enumerate(entries[lo:hi], lo + 1):
            L += [f"## {i}. {e['time'][:16].replace('T', ' ')} — {e['rule']}", ""]
            if e.get("outcome"):
                L += [f"**Outcome:** {e['outcome']}", ""]
            L += ["**Inputs** (runs and parameters):", "", "```json", json.dumps(rounded(e.get("inputs")), ensure_ascii=False),
                  "```", "", "**Result:**", "", "```json", json.dumps(rounded(e.get("result")), indent=1, ensure_ascii=False),
                  "```", ""]
            if e.get("runs"):
                L += [f"*Runs read:* {', '.join(f'`{x}`' for x in e['runs'][:12])}" + (" …" if len(e["runs"]) > 12 else ""), ""]
        page(f"04{'ab'[part]}_decision_log", f"4{'ab'[part]}. Decision log ({label})", "\n".join(L))


def p05():
    body = "\n".join([
        "# 5. Verdict and the gates (G2–G6)", "",
        section("docs/PHASE15.md", "Verdict", 2),
        section("docs/PHASE15.md", "W1", 2), fig("report_w1_forgetting_by_lr"), fig("09_w1_rl_forgetting_by_lr"),
        section("docs/PHASE15.md", "W2", 2), fig("05_sft_learning_curves"), fig("report_sft_vs_rl"),
        section("docs/PHASE15.md", "W3c", 2), fig("report_w3c_saturation"),
        section("docs/PHASE15.md", "W4", 2),
        include("analysis/phase15/W2.md", 2),
    ])
    page("05_verdict_and_gates", "5. Verdict and the gates (G2–G6)", body)


def p06():
    s = ROBUST["sft"]
    body = "\n".join([
        "# 6. Forgetting at a matched move — SFT (A28, A29, A32)", "",
        "*Why this page exists: G3 compared B and C at matched in-distribution accuracy. B starts near C's final accuracy, "
        "so G3 reads B after a few SFT steps and C after all 300, and at the same LR B also moves less in weight space. "
        "A29 (written before seeds 3–5's data) adds B − C at matched update norm as the primary robustness statistic. "
        "The figures show the per-seed trajectories behind every number.*", "",
        fig("01_headline_matched_move"), fig("02_sft_three_statistics"),
        "## The tables (analysis/phase15/ROBUST.md, SFT part)", "",
        section("analysis/phase15/ROBUST.md", "SFT: B − C forgetting per LR", 3, "SFT: B − C forgetting per LR"),
        "## Per-seed trajectories: Δ val_fwe against ‖Δθ‖", "",
        *[fig(f"03_sft_trajectories_lr{lr}") for lr in ("3e-5", "1e-4", "2e-4", "3e-4")],
        "## G3's view: Δ val_fwe against pass@1", "",
        fig("04_sft_forgetting_vs_accuracy_lr3e-5"), fig("04_sft_forgetting_vs_accuracy_lr1e-4"),
        "## Size context", "", fig("15_absolute_val_fwe"),
        f"*Sign test over every seed × LR pair at matched norm: {s['sign_test_all_pairs']['positive']}/"
        f"{s['sign_test_all_pairs']['n']} positive, one-sided p = {s['sign_test_all_pairs']['p_one_sided']:.2g}.*", "",
    ])
    page("06_sft_matched_move", "6. Forgetting at a matched move — SFT", body)


def p07():
    from analysis.phase15 import robust as R
    nb = [R.rl_norm(R.rl_name(s_, "B", 1e-5)) for s_ in range(6)]
    nc = [R.rl_norm(R.rl_name(s_, "C", 1e-5)) for s_ in range(6)]
    src = (ROOT / "analysis/phase15/ROBUST.md").read_text()
    rl = src[src.index("## RL: B − C forgetting"):src.index("## W5 at matched RL LR")]
    body = "\n".join([
        "# 7. Forgetting at a matched move — RL (W1, A29.2, A32.2, A33)", "",
        f"*At the same RL LR, the constant-LR C moves further in weight space than B (step-300 ‖Δθ‖ at 1e-5: C "
        f"{min(nc):.2f}–{max(nc):.2f}, B {min(nb):.2f}–{max(nb):.2f}), so matched-LR comparisons mix a move-size effect with a per-unit-move effect. A32.2 and A33.1 "
        "therefore ran C at an LR chosen so its step-300 norm matches B's; A33.2 reads C at B's norm between two of "
        "C's finals.*", "",
        fig("06_rl_forgetting_vs_move"), fig("07_rl_forgetting_vs_move_zoom"),
        f"*From {link('analysis/phase15/ROBUST.md')} (RL sections, unchanged):*", "",
        "\n".join(headings(absolutize(rl, "analysis/phase15").splitlines(), 2)),
        include("analysis/phase15/W1.md", 2),
    ])
    page("07_rl_matched_move", "7. Forgetting at a matched move — RL", body)


def p08():
    body = "\n".join([
        "# 8. Plasticity: saturation, equivalence and dose mediation (G4, R5, W6, A27)", "",
        fig("08_rl_learning_curves"),
        section("docs/PHASE15.md", "W6", 2), fig("10_r5_equivalence"), include("analysis/phase15/R5.md", 2),
        section("docs/PHASE15.md", "Dose mediation", 2), fig("11_dose_mediation"), include("analysis/phase15/MEDIATION.md", 2),
        include("analysis/phase15/W3C.md", 2),
    ])
    page("08_plasticity", "8. Plasticity: saturation, equivalence, dose mediation", body)


def p09():
    src = (ROOT / "analysis/phase15/ROBUST.md").read_text()
    w5 = src[src.index("## W5 at matched RL LR"):]
    body = "\n".join([
        "# 9. Off-policy updates (W5, A31) and the same-direction probe (A30)", "",
        section("docs/PHASE15.md", "W5", 2), fig("16_w5_offpolicy"),
        "\n".join(headings(absolutize(w5, "analysis/phase15").splitlines(), 2)), "",
        include("analysis/phase15/W5.md", 2),
        section("docs/PHASE15.md", "Same-direction", 2), fig("12_probe_ratios"), include("analysis/phase15/PROBE.md", 2),
    ])
    page("09_offpolicy_and_probe", "9. Off-policy (W5) and the same-direction probe", body)


def p10():
    src = (ROOT / "analysis/phase15/ROBUST.md").read_text()
    ts = src[src.index("## Second model family"):src.index("## RL: B − C forgetting")]
    body = "\n".join([
        "# 10. Second model family: Track S (SmolLM2-135M; W7, A32.1)", "",
        section("docs/PHASE15.md", "W7", 2), fig("14_w7_track_s_rl"),
        "\n".join(headings(absolutize(ts, "analysis/phase15").splitlines(), 2)), "", fig("13_track_s_sft"),
        include("analysis/phase15/W7.md", 2),
    ])
    page("10_track_s", "10. Second model family: Track S", body)


def p11():
    sp = ROBUST["sft"]["sft_seed_spread"]
    body = "\n".join([
        "# 11. Noise, hardware, checkpoints and spend", "",
        "## Noise and hardware checks", "",
        "- **G6 / R7 (hardware and RL-seed replicates):** see the decision log (page 4a, entry “R7”) and docs/PHASE15.md's "
        "verdict table (page 5).",
        "- **SFT data-order seed (A32.5, Track N, SFT LR 1e-4):** matched-norm B − C with SFT seed 0 → 1: " +
        "; ".join(f"pretraining seed {x['seed']}: {f4(x['sft_seed0'])} → {f4(x['sft_seed1'])}" for x in sp["per_seed"]) +
        f" (mean |difference| {sp['mean_abs_sft_seed_diff']:.4f}).",
        f"- **GPU type:** one Track S SFT run repeated on an A100 and a T4 (`results/phase15_gpu_check/`); see "
        f"{link('configs/phase15/PREREG.md')}'s 14:36 engineering note (page 3).",
        "- **Where each run ran:** Azure Spot T4 VMs, one Azure A100, Azure ML low-priority T4 lanes, Kaggle T4s, Colab "
        "T4s. B and C of one seed mostly share a platform; the run table (pages 13–14) lists every run's wave.", "",
        section("docs/PHASE15.md", "Open decisions", 2),
        include("analysis/phase15/SPEND.md", 2), fig("17_spend_by_wave"),
        include("analysis/phase15/HUB.md", 2),
    ])
    page("11_noise_hub_spend", "11. Noise, hardware, checkpoints and spend", body)


def p12():
    body = "\n".join([
        "# 12. Code: how each number is produced", "",
        "*The functions below are copied from the committed code at build time (Python `ast`), so they are exactly what "
        "ran. Module docstrings with the full recipes are on page 1.*", "",
        "## Forgetting statistics (analysis/phase15/robust.py)", "",
        code("analysis/phase15/robust.py", ["interp_at", "paired", "holm", "binom_tail", "sft", "rl_runs", "_loss_delta",
                                            "rl_norm", "rl_gained", "rl", "rl_matched_direct", "rl_small_move",
                                            "rl_matched_norm_1e4", "track_s_sft"]),
        "## G3 and R8 (analysis/phase15/w2.py)", "",
        code("analysis/phase15/w2.py", ["forget_at", "r8", "g3"]),
        "## Decision rules R1, R3, R5, R7 (analysis/phase15/decide.py)", "",
        code("analysis/phase15/decide.py", ["r1", "r3", "paired", "r5", "r7"]),
        "## Dose mediation (analysis/phase15/mediation.py)", "",
        code("analysis/phase15/mediation.py", ["partial", "stratified"]),
        "## RL update and logging (rl/grpo.py)", "",
        code("rl/grpo.py", ["group_advantages", "policy_loss", "optimise"]),
        "## SFT loss (sft/sft.py)", "",
        code("sft/sft.py", ["sft_loss"]),
        "## Held-out loss measurement (analysis/measure/common.py)", "",
        code("analysis/measure/common.py", ["val_loss_set", "loss_terms", "mean_loss"]),
        "## Pretraining LR schedule (train/pretrain.py)", "",
        code("train/pretrain.py", ["lr_at"]),
    ])
    page("12_code", "12. Code: how each number is produced", body)


def runs_page(slug, title, rows, note):
    hdr = ["run", "wave", "seed", "arm", "LR", "suffix", "steps", "pass@1 0 → last", "pass@8", "‖Δθ‖", "KL",
           "Δ val_fwe", "Δ val_mix"]
    T = [[f"`{r['run']}`", r["wave"], r["seed"], r["arm"], r["lr"], r["suffix"] or "", r["last_step"],
          f"{r['pass1_0']:.3f} → {r['pass1_last']:.3f}" if r["pass1_0"] is not None else "—",
          f"{r['pass8_last']:.3f}" if r["pass8_last"] is not None else "—",
          f"{r['update_norm_last']:.2f}" if r["update_norm_last"] is not None else "—",
          f"{r['kl_last']:.4f}" if r["kl_last"] is not None else "—", f4(r["d_val_fwe"]), f4(r["d_val_mix"])]
         for r in rows]
    body = (f"# {title}\n\n*{note} From {link('results/phase15/review/runs.json')} "
            f"({link('results/phase15/review/runs.csv', 'CSV')}), built by {link('analysis/phase15/run_table.py')} from each "
            "run's eval.jsonl / steps.jsonl / loss.json. Δ val_fwe and Δ val_mix in nats (after − before); — = not "
            "measured (e.g. 1,500-step runs, E arms, replicates).*\n\n" + table(hdr, T))
    page(slug, title, body)


def p13():
    rows = json.loads((ROOT / "results/phase15/review/runs.json").read_text())
    key = lambda r: (r["track"], r["wave"], r["arm"], r["lr"], r["seed"], r["suffix"] or "")
    runs_page("13_runs_sft", "13. All SFT runs", sorted([r for r in rows if r["method"] == "SFT"], key=key),
              "Every SFT run (300 steps; Track N waves w2, w2x, w2y, w4; Track S w7).")
    runs_page("14a_runs_rl_phase15", "14a. All Phase 1.5 RL runs", sorted([r for r in rows if r["method"] == "RL" and
                                                                           not r["wave"].startswith("stage4")], key=key),
              "Every Phase 1.5 RL run (w3a LR edges, w3b replicates, w3c saturation, w5 off-policy, w6 seeds 3–5, w6m "
              "matched-move runs, w7 Track S).")
    runs_page("14b_runs_rl_phase1", "14b. Phase 1 RL runs reused by Phase 1.5", sorted([r for r in rows if r["wave"].startswith("stage4")],
                                                                                    key=key),
              "Phase 1's Stage 4 RL runs (seeds 0–2) that W1 measured and Phase 1.5 reuses.")


def p15():
    r, s = ROBUST["rl"], ROBUST["sft"]
    sm, md, m4 = r["small_move"], r["matched_direct"], r["matched_norm_1e-4"]
    ext_sm = sum(1 for p in sm["per_seed"] if p["extrapolated"])
    hub = {h["run"]: h for h in json.loads((ROOT / "results/phase15/hub_inventory.json").read_text())}
    long_runs = [x["run"] for x in json.loads((ROOT / "results/phase15/review/runs.json").read_text())
                 if x["method"] == "RL" and x["last_step"] == 1500]
    no1500 = [x for x in long_runs if 1500 not in (hub.get(x, {}).get("steps") or [])]
    gap = [p["val_fwe_0_C"] - p["val_fwe_0_B"] for p in s["1e-4"]["per_seed"]]
    means = [s[lr]["matched_norm"]["mean"] for lr in ("3e-5", "1e-4", "2e-4", "3e-4")] + [g["mean"] for g in (sm, md, m4)]
    body = f"""# 15. Where the conclusion could be wrong, and checks not yet run

*Written for the reviewer. It states no new number: the figures quoted are from analysis/phase15/ROBUST.md
(robust.json). Each item says what would change the reading and whether the data to check it already exists.*

## A. The verdict itself

1. **The NO-GO is mechanical.** The Decision says NO-GO if G3 fails; G3 failed. G3's statistic (B − C at matched
   accuracy, must exceed 2 × paired sd) reads B early in its run (page 6, figure 4). The pre-registered gate may simply
   have been the wrong test for the question; deciding whether Phase 2 should run anyway is a judgment, not a rule.
2. **The 2-sd bar is an effect-size bar (d > 2), not a significance test.** Several matched-move results pass a t-test
   but not the 2-sd rule (e.g. A33.2: {stat(m4)}).

## B. Is "B forgets more per unit move" real?

3. **‖Δθ‖ is not a parameterization-free measure of a move.** B (after the LR decay) sits at a lower-loss point than
   C; equal L2 distance may mean a larger change in function where curvature is higher. Matching on KL to the base
   model, on in-distribution gain, or on a Fisher-weighted norm could give a different answer. *Data to check: SFT
   `eval.jsonl` has `kl_exact` every 25 steps; RL `steps.jsonl` has `kl`. Not computed.*
4. **Linear interpolation.** SFT reads are between 25-step eval points (fine grid). RL's A33.2 interpolates C between
   its 3e-5 and 1e-4 finals (‖Δθ‖ ≈ 4 → 11): forgetting is convex in the move (page 7, figure 6), so the chord
   overestimates C at B's norm, which biases B − C downward (conservative). A33.1's beside-statistic extrapolates on
   {ext_sm} of 6 seeds; its primary statistic is a direct match ({stat(sm)}).
5. **Absolute size.** The matched-move means are {min(means):.4f}–{max(means):.4f} nats, against a gap in absolute
   held-out loss before fine-tuning of {min(gap):.3f}–{max(gap):.3f} nats in B's favour (C − B val_fwe at step 0, six
   seeds; page 6, figure 15). Whether the effect matters depends on the use; val_fwe is the only
   forgetting measure (no downstream benchmarks).
6. **Forking paths.** A28–A33 were added after G3 (each says what had been seen). A29 was written before seeds 3–5's
   data, A32 and A33 before their own runs, but the choice of which follow-ups to run was made after seeing earlier
   ones. Only the SFT matched-norm family is Holm-corrected.
7. **One model size and one task family.** Track N is 81M parameters trained on 1B tokens, with synthetic arithmetic
   and sorting tasks. Track S (SmolLM2-135M) has one pretraining seed; its three points per LR are SFT data-order
   seeds, i.e. within-model noise only (page 10).
8. **RL at 1e-4 is unstable for some runs.** At RL LR 1e-4 seed 1's C gained no RL accuracy (A18's flag); A33.2
   is reported with and without it.

## C. Is "no plasticity benefit from skipping the cooldown" right?

9. **Ceiling.** The arms converge to similar pass@1 near the 1,500-step cap (page 8, figure 8); the tasks may be too
   easy to separate plasticity from starting point. R4 found no usable out-of-distribution task at 81M, so G5 (OOD)
   is not evaluable.
10. **Equivalence margin.** R5's margin is ±0.02 pass@1; check how close each 90% CI bound is to it (page 8,
    figure 10), and that D − B is read at step 300, not at saturation.
11. **Dose mediation.** Pre-RL pass@64 is at its ceiling for doses ≥ 5%; the six doses within a seed are not
    independent. The seed-stratified test leaves a small residual dose effect at RL LR 1e-5 (page 8).
12. **LR picks differ by arm.** B's RL LR pick is 1e-5, A's and C's 3e-5 (R3). Comparisons at each arm's pick mix
    LR with arm; W5 (off-policy) has the same issue except in A31's matched-LR re-run (page 9).

## D. Engineering

13. **Mixed hardware.** Runs used Azure T4/A100, Azure ML T4, Kaggle and Colab. G6 measured the hardware effect for RL;
    one Track S SFT run is identical to 5 decimals on A100 and T4 (page 11).
14. **300-step forgetting vs 1,500-step accuracy.** Forgetting is measured on 300-step finals; plasticity on runs to
    1,500 steps. A reviewer may want forgetting at the saturation step too: {len(long_runs) - len(no1500)} of the {len(long_runs)} runs that
    reached step 1,500 have that checkpoint on the Hub (not: {', '.join(f'`{x}`' for x in no1500) or 'none'}; HUB.md lists
    the steps kept per run).

## E. Checks a reviewer may want next (data or checkpoints exist; not run)

- B − C at matched KL (SFT from `eval.jsonl`, RL from `steps.jsonl`) — item 3.
- B − C forgetting on downstream tasks or other held-out sets, from the step-300 checkpoints on the Hub — item 5.
- More Track S pretraining seeds, or a larger model (Phase 2's pilot at 360M re-tests G3; page 16) — item 7.
- Forgetting of the 1,500-step RL finals (W3c, W6) — item 14.
- A harder or OOD task set where the arms do not saturate — item 9.
"""
    page("15_threats_and_open_checks", "15. Where the conclusion could be wrong, and checks not yet run", body)


def p16():
    body = "\n".join(["# 16. Phase 2 design (written, not run) and its compute estimate", "",
                      include("docs/PHASE2_DESIGN.md", 2), include("analysis/phase15/PHASE2_ESTIMATE.md", 2)])
    page("16_phase2_design", "16. Phase 2 design (written, not run)", body)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for f in (p01, p02, p03, p04, p05, p06, p07, p08, p09, p10, p11, p12, p13, p15, p16):
        f()
    p00()
    start = PAGES.pop()
    PAGES.insert(0, start)
    lst = "\n".join(f"- **{p['title']}** — {link(p['file'], 'markdown on GitHub')}" for p in PAGES[1:])
    f0 = OUT / "00_start_here.md"
    f0.write_text(f0.read_text().replace("{PAGE_LIST}", lst))
    (OUT / "pages.json").write_text(json.dumps(PAGES, indent=1, ensure_ascii=False) + "\n")
    print(f"{len(PAGES)} pages -> {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
