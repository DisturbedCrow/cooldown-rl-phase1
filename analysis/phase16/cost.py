"""Phase 1.6 P2.3: cost sheet of the 1.7B matrix (and the same at 360M) from Part 2's measured rates.

    python analysis/phase16/cost.py        # writes analysis/phase16/COST.md and results/phase16/p2/cost.json

The matrix (the prompt's P2.3): branches C and B continued from the pre-decay checkpoint for 2B tokens at SmolLM2's
batch; D = merge (a weight average, no GPU); geometry (R10) on 4 models (A = pre-decay, B, C, D); per model SFT x 2
LRs, GRPO k = 1 x 2 RL seeds, GRPO k = 4 x 1 (each 300 steps, as every small-scale run); forgetting on val_fwe (L512)
+ MMLU/HellaSwag/ARC-easy (lm-eval, the smoke's limits) and learning on GSM8K test pass@1/8 (1,319 problems, 8
samples) for each of the 4 bases and 20 finals. Every rate is read from a Part 2 result file; every assumption that
turns a rate into an item is printed beside the item. A missing input prints "pending" and leaves its item out of the
totals (which then say so). Prices: retail Spot as in SPEND16 (A100 $0.970/h).
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
P2 = ROOT / "results/phase16/p2"
MD = ROOT / "analysis/phase16/COST.md"
OUT = P2 / "cost.json"
A100_USD = 0.970
GSM8K_TEST = 1319
TOKENS_BRANCH = 2e9
HVPS_PER_MODEL = 64 + 20 + 8  # trace at R10's minimum (every P1.1 model stopped at 64), lambda_max 20, c(g) 2x2 doubled
STEPS = 300
SFT_EXAMPLES = 64


def load(rel):
    p = P2 / rel
    return json.loads(p.read_text()) if p.exists() else None


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def gsm_sft_tokens():
    """Mean tokens of one GSM8K placeholder SFT example (4-shot prompt + solution) with the SmolLM2 tokenizer."""
    from transformers import AutoTokenizer
    from rl import problems as P
    from rl.policy import encode
    tok = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-135M")
    cfg = P.load_task_config(str(ROOT / "configs/phase16/task_config_p2_gsm8k.json"))
    ev = P.eval_problems(cfg["tasks"], 64, 0)
    pr = P.Prompter(cfg["tasks"], cfg["few_shot"], cfg["few_shot_seed"], "\n\n", exclude={p["question"] for p in ev})
    batch = P.rl_batch(cfg["tasks"], 64, 0, 1, pr.shot_questions())
    lens = [len(encode(tok, pr.prompt(p) + p["text"][len(P.gen.prompt_of(p["question"])):])) for p in batch]
    return sum(lens) / len(lens)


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


def main():
    try:
        gsm_tokens = gsm_sft_tokens()
    except Exception as exc:  # no tokenizer download: the SFT item stays pending
        gsm_tokens, err = None, str(exc)[:200]
    res = {"gsm_sft_tokens_mean": gsm_tokens, "sizes": {}}
    lines = ["# Phase 1.6 P2.3 — cost sheet of the 1.7B matrix (and at 360M)", "",
             "Generated by `analysis/phase16/cost.py` from Part 2's result files; do not edit. GPU-hours on an A100 80 GB "
             f"at ${A100_USD}/h (retail Spot, as SPEND16). Two GPUs: the same GPU-hours, wall time halved (the items "
             "are independent runs; branches B and C run side by side). Every assumption is in the item's last column.",
             ""]
    for size in ("1700M", "360M"):
        r = rates(size, gsm_tokens)
        its = items(r)
        done = [x for x in its if x[1] is not None]
        tot = sum(x[1] for x in done)
        res["sizes"][size] = {"rates": r, "items": [{"item": a, "gpu_h": b, "how": c} for a, b, c in its],
                              "total_gpu_h_known": tot, "pending": [a for a, b, _ in its if b is None]}
        lines += [f"## {size}", "", "| item | A100-h | $ | how |", "| --- | --- | --- | --- |"]
        for a, b, c in its:
            lines.append(f"| {a} | {'pending' if b is None else f'{b:.1f}'} | "
                         f"{'—' if b is None else f'{b * A100_USD:.0f}'} | {c} |")
        pend = [a for a, b, _ in its if b is None]
        lines += [f"| **total{' (without pending items)' if pend else ''}** | **{tot:.1f}** | **{tot * A100_USD:.0f}** | |",
                  "", f"Wall time: one A100 ≈ {tot / 24:.1f} days; two GPUs ≈ {tot / 48:.1f} days"
                  f"{' (pending items excluded)' if pend else ''}.", "",
                  "Measured rates: " + "; ".join(f"{k} {v:.3g}" for k, v in r.items()
                                                 if isinstance(v, (int, float))) + ".",
                  "Sources: " + "; ".join(f"{k}: {v}" for k, v in r["sources"].items()) + ".", ""]
    lines += ["## Readiness findings that decide the hardware (from the smokes; see STATUS and PREREG A37–A41)", "",
              "- 1.7B, GSM8K-style prompts: GRPO fits one A100 only at vLLM 0.20 (R12 ladder step 1) and then peaks above "
              "R12's 76 GB; the HF-generation reference and SFT at micro-batch 16 run out of memory. With vLLM on a second "
              "GPU the trainer's own allocation is the GRPO smoke's `mem_alloc_gb` (see rates above: the GRPO config row).",
              "- vLLM `sync_err` is above R12's 0.002 at both sizes; fp16 autocast overflows SmolLM2-360M (diagnostic: "
              "fp32 hidden states up to 7.9e4 > 65,504) and leaves 1.4x headroom at 1.7B. A bf16 recipe is the human's call.",
              ""]
    MD.write_text("\n".join(lines))
    OUT.write_text(json.dumps(res, indent=1, default=str) + "\n")
    print(json.dumps({s: {"total_gpu_h_known": v["total_gpu_h_known"], "pending": v["pending"]}
                      for s, v in res["sizes"].items()}))


if __name__ == "__main__":
    main()
