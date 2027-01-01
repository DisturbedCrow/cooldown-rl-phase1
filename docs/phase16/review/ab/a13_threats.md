# 13. Where the Part 1 readings could be wrong, and checks not yet run

*For the reviewer. Numbers here are formatted at build time from results/phase16/offpolicy/offpolicy.json and the generated tables named; nothing is new.*

## P1.2 off-policy dose

1. **R11 only detects entropy collapse, not entropy blow-up.** Entropy mean over steps 251–300 (`steps.jsonl`): k = 2 0.008–0.016, k = 8 0.026–0.591, k = 16 0.603–2.077 (A and B, seeds 0–2). Δ `val_fwe`: k = 8 0.259–0.477, k = 16 0.620–0.799 nats; `kl_exact` at k = 16 0.076–1.362. R11 called all k = 16 runs "healthy" (its clauses: entropy < 0.005 and a pass@1 drop > 0.10, or non-finite steps). The k = 16 runs may be in a different regime (policy drift), so they may not measure the same "dose" as k ≤ 8 (figure on page 7).
2. **The pre-registered test is not significant.** 7/9 pairs, one-sided p = 0.090; adding k = 16: 9/12, p = 0.073. The per-seed log–log slope difference B − A is -0.143, -0.168, -0.033 (k ≤ 8): in relative terms B's forgetting rises *slower* with k than A's, while the absolute rises favour B > A on most pairs. Which scale the question should be read on is a judgment.
3. **Mixed measurement hardware.** k = 2/8 finals were measured on the A100 and on Azure ML T4 nodes; k = 16 on the VM T4s (A42.1, page 12's host table). G6's hardware effect on pass@1 was +0.001/−0.003.
4. **One RL LR (3e-5) for both arms** in P1.2; B's own R3 pick is 1e-5, so B at 3e-5 is further from its tuned LR.

## P1.1, P1.4, P1.5

5. **A38 (hub kernels).** The transformers default swapped in a SiLU kernel without double-backward, which silently corrupted one θ₀ HVP (`curv-s-D`) before the fix; the self-check now runs in every curvature process (`invalid_results.json`, page 12). Any curvature number computed before A38 and not in that list was re-checked by the record scan described in A38 (page 6) — a reviewer may want to re-run one θ₀ to confirm.
6. **Predictors are fitted across arms, LRs and algorithms pooled**; Spearman ρ across a pool dominated by LR (move size) can be high even if the curvature term adds little beyond ‖Δθ‖² (compare the P, `Q_tr` and norm2 rows of PREDICTOR.md's Δ table, page 6).
7. **P1.4 readings are "does not hold" in all six cells** (page 8): the shared-direction mechanism the prereg predicted is not supported; whether that weakens Paper A's story is for the reviewer.
8. **P1.5 measures int4 loss on the pre-fine-tuning models only**; no fine-tuned model was quantised.

## Part 2 (1.7B readiness)

9. **The 1.7B GRPO smoke on the Track S tasks had zero reward** (uninformative for learning; page 10), the GSM8K smoke's memory peak exceeded the acceptance bound, and the 1.7B training rate is a lower bound (micro-batch 1 only). The cost sheet (COST.md) is built from these rates. See page 10's "Readiness findings".
10. **Precision.** At 360M the fp32 activations exceed fp16's range (page 10, dtype probe); the 1.7B run's fp16 headroom is small. bf16 vs fp16 for the matrix is a human decision.

## Checks a reviewer may want next

- Re-run P1.2 with an entropy-drift clause (or read forgetting at matched KL instead of matched k).
- Forgetting at matched `kl_exact` across SFT and RL (the data exist in the P1.2/P1.3 measurements).
- A fine-tuned-model quantisation check (P1.5 extension).
- A 1.7B GRPO smoke on a task with non-zero reward at step 0 (GSM8K ran at 1.7B; page 10).
