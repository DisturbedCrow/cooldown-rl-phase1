# Stage 2 — Track N pretraining (Runpod RTX 4090)

## LR sweep (pre-registered rule: configs/stage2/LR_SWEEP_PREREG.md, incl. amendments of 2026-12-27)

Four 100M-token runs on pod `seed0-a` (1 × RTX 4090, 48 GB variant), 2026-12-26 22:03–22:56 UTC, code `3d1089e`:
nano_50m, 131,072 tokens/step (micro-batch 32 × accumulation 4 × 1,024), 8M-token warmup then constant LR,
AdamW β=(0.9, 0.95), wd 0.1, clip 1.0, fp16 + GradScaler, fused AdamW + torch.compile. The rule was applied on the pod
by `analysis/lr_pick.py` the moment the sweep finished; raw logs in `results/stage2/n-sweep-*/`, decision in
[`results/stage2/lr_pick.json`](../results/stage2/lr_pick.json).

![LR sweep](fig/stage2_sweep.png)

| Peak LR | 1. non-finite steps ≤ 1% | 2. no loss spike after warmup | 3. final full val_mix within tolerance | 4. no upward drift | Finished | Stable |
| --- | --- | --- | --- | --- | --- | --- |
| 1e-3 | pass (0.00%) | pass | pass (3.9988) | pass | yes | **yes** |
| 2e-3 (pick) | pass (0.00%) | pass | pass (3.9536) | pass | yes | **yes** |
| 4e-3 | pass (0.00%) | pass | **fail** (4.7922) | pass | yes | no |
| 1e-3, seed 1 (noise run) | pass (0.00%) | pass | n/a (3.9627) | pass | yes | n/a |

Tolerance 2.0% (seed noise at 1e-3 0.90%); best final full val_mix 3.9536. Pick: **2e-3**, the largest LR that passes all four clauses.


**Pick: peak LR 2e-3.** Tolerance stayed at 2.0%: the seed-1 run at 1e-3 ended 3.963
against seed 0's 3.999, a 0.90% difference (below 2%, so
the tolerance is not widened). 4e-3 was stable in the narrow sense (no non-finite steps, no spike, no drift) but ended
21% worse on val_mix, so clause 3 rejects it; the largest LR passing all four clauses is 2e-3. The seed-0 2e-3 run is
resumed (not restarted) into the seed-0 stable run (amendment 4), so its first 100M tokens are this sweep run.

Throughput on real data (median tok/s after step 50, from each `train_log.csv`): lr1e-3-s0 167.7k, lr2e-3-s0 168.0k, lr4e-3-s0 168.9k, lr1e-3-s1 168.0k (benchmark 176.0k on random tokens; guard
150k). All four runs: 763 steps, 0 non-finite steps.

![Throughput](fig/stage2_throughput.png)

**What it means.** At 50M parameters and 100M tokens, 2e-3 and 1e-3 end within 1.1% of each other and 4e-3 is clearly
too large; the chosen LR sits at the upper edge of the good range, which is what the brief asks for (a large-LR
stable phase). The sweep's seed noise (0.9% at 100M tokens) is an early hint of the seed std the G1 gate will use;
it is measured properly on the full 1.0B-token arms.
