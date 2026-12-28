# Track S (SmolLM2-135M re-warm, one seed): Stage 3 arms and pre-RL numbers

*Updated 2026-12-28 16:30 IST.*
- **What is final:** the re-warm (A_S), B_S, both C_S attempts (**unstable 2 of 2**), the calibration of A_S, B_S and the exploratory Cx, Dx, **all 8 Track S RL runs**, and **the measurements of A_S, B_S, Cx and Dx** (16:15 IST).
- **Pending:** the human's call on Cx/Dx.
- *Correction (13:00):* commit `4bd3190` (10:46) deleted the C_S verdict, the Track S RL table and the Cx/Dx calibration from this file by mistake. They are restored below, with the Cx/Dx RL rows that commit meant to add.

## The arms

| Arm | Schedule from the re-warm (52.4M tokens) | Tokens | Non-finite steps | val_mix (full) | Where |
| --- | --- | ---: | ---: | ---: | --- |
| A_S | none: the end of the 200-step re-warm from SmolLM2-135M pre-decay | 52.4M | 0 | 2.396 | pod S (4090) |
| **B_S** | linear decay 3e-3 → 0 | 552.6M | 0 | **2.315** | pod S (4090) |
| C_S, attempt 1 | constant 3e-3 | 552.6M | **1,000** (NaN from step 1,109) | NaN | pod S (4090) |
| D_S, attempt 1 | uniform merge of attempt 1's 20 snapshots | — | — | NaN (NaN snapshots) | pod S |
| **C_S-r2** | constant 3e-3, s-C's exact job | stopped at 519.8M (step 1,982 of 2,108) | 9 | — (**stopped by clause 2**: loss 3.35 > 1.5 × 2.196) | Azure A100 |
| D_S-r2 | merge of C_S-r2's 20 snapshots | — | — | not built (C_S-r2 did not finish) | — |
| *Cx (exploratory)* | *C_S-r2's 452.4M-token snapshot (≈ step 1,726), before its instability* | *452.4M* | *1 (step 591)* | — | *Azure A100* |
| *Dx (exploratory)* | *merge of C_S-r2's 16 snapshots 77.4M–452.4M (before its instability)* | *≤ 452.4M* | — | *2.319* | *Azure A100* |

Sources: `results/stage3/track-s/{s-stable,s-B,s-C,s-D,s-C-r2,s-D-r2x}/`.

- **Cooldown effect on loss:** B_S − A_S = −0.081 nats on val_mix (full validation).
- **C_S attempt 1:**
  - The loss was finite up to step 1,108. Grad-norm reached 1.13 at step 1,107 (typical 0.1–0.25).
  - From step 1,109 the loss was NaN, and it stayed NaN to the end: the early-stop watch covered stable-phase runs only.
  - Cost: part of pod S (≈ $3.77 for the whole pod).
- **C_S-r2:**
  - It shares s-C's seed, data order and branch point, on a different GPU.
  - It tracked attempt 1 closely early on: step 280 loss 2.3804 on both, step 320 2.3084 vs 2.3078.
  - It **passed step 1,109 without diverging** (loss 2.391 there), so attempt 1's NaN at that step was not deterministic in the recipe.
  - It became unstable later instead (next section).

## C_S verdict (pre-registered reading, `configs/stage3/TRACK_S_C_RERUN.md`)

**C_S is unstable at constant 3e-3 on 135M: 2 of 2 attempts.**

| Attempt | Where | What happened |
| --- | --- | --- |
| 1 | 4090 | NaN from step 1,109 |
| 2 | A100 | passed 1,109; burst of 8 non-finite steps at 1,757–1,766; grad-norm 0.3–0.7; loss up from ≈ 2.35 to 2.5; then clause 2 at step 1,982 (loss 3.35) |

- Nothing was re-tried and no LR was changed.
- **Exploratory, pending the human's call:**
  - **Cx** = the 452.4M-token snapshot (≈ step 1,726), before the instability.
  - **Dx** = the merge of the 16 pre-instability snapshots: full val_mix **2.319**, against B_S's 2.315. It saw ≈ 100M fewer tokens than B_S, so the two are not the pre-registered equal-token pair.

## Track S RL (A100 GRPO slots; frozen Track S tasks; 300 steps; pass@1 at T = 1)

| Arm @ RL LR | pre-RL pass@1 | final pass@1 | Δ |
| --- | ---: | ---: | ---: |
| A_S @ 1e-5 | 0.208 | 0.873 | +0.665 |
| **A_S @ 3e-5 (pick)** | 0.209 | **0.899** | +0.690 |
| **B_S @ 1e-5 (pick)** | 0.948 | **0.982** | +0.034 |
| B_S @ 3e-5 | 0.948 | 0.973 | +0.026 |
| *Cx @ 1e-5 (exploratory)* | *0.901* | *0.981* | *+0.080* |
| *Cx @ 3e-5 (exploratory)* | *0.901* | *0.974* | *+0.073* |
| *Dx @ 1e-5 (exploratory)* | *0.927* | *0.977* | *+0.050* |
| *Dx @ 3e-5 (exploratory)* | *0.927* | *0.979* | *+0.052* |

Sources: `results/stage4/azure/rl-s-*/` (`eval.jsonl`; every run reached step 300 with 0 skipped steps). `rl-s-Dx-lr3e-5/segment.json` was rebuilt from the run's own step-300 `rl_state.json` after a power cut emptied it, and is marked `"reconstructed"`.

- **A_S gains a lot but ends below B_S.** B_S starts at the ceiling (0.948) and ends at 0.97–0.98.
- At the picks, **A_S − B_S = −0.083**: the same sign as Track N's A − B (−0.067). This is one seed, with B_S's headroom ≈ 0.05.
- **Exploratory Cx and Dx end level with B_S**: within 0.006 of B_S at the same RL LR (Cx −0.001 / +0.000, Dx −0.005 / +0.005 at 1e-5 / 3e-5). All three start and end near the ceiling, so these rows carry no reading on sharpness or on H2. They are not pre-registered arms.

### Exploratory Cx, Dx: pre-RL pass@1 / pass@32 on the frozen cells (same calibration grid as pod S)

| Model | add 3 | sub 2 | sort 7 |
| --- | --- | --- | --- |
| *Cx (exploratory)* | 0.984 / 1.000 | 0.881 / 1.000 | 0.865 / 1.000 |
| *Dx (exploratory)* | 0.996 / 1.000 | 0.994 / 1.000 | 0.820 / 1.000 |

Like B_S, both are near the ceiling (pass@1 0.82–0.996). Track S RL on them has as little room as on B_S. Source: `results/stage3/track-s/calib-s-r2/`.

## Pre-RL pass@k on the frozen Track S RL tasks

The task config was frozen by the calibration of A_S (`configs/stage4/task_config_track_s.json`): add 3 + sub 2 + sort 7, answer marker `Final answer:`. The values below are pod S's calibration sweep (val split, 16 problems × 32 samples, T = 1).

| Cell | A_S pass@1 | A_S pass@32 | B_S pass@1 | B_S pass@32 |
| --- | ---: | ---: | ---: | ---: |
| add 3 | 0.307 | 0.750 | 0.988 | 1.000 |
| sub 2 | 0.158 | 0.625 | 0.971 | 1.000 |
| sort 7 | 0.119 | 0.750 | 0.955 | 1.000 |

**B_S is at the ceiling** on the cells chosen for A_S: its pass@1 is 0.955–0.988. This is the same headroom problem that motivated X1 in Track N. Track S RL on B_S therefore has almost no room to gain, so its Δ cannot be read as a sharpness effect.

## Measurements of A_S, B_S and the exploratory Cx, Dx (done 2026-12-28 16:15 IST)

Azure Spot A100 80 GB, pod S's arguments, with `--micro_batch 1` (memory only):
- **Loss surface:** 8 fixed val_mix batches × 16 × 1,024 tokens.
- **Trace:** Hutchinson, 20 probes (± standard error). **λ_max:** 20 power iterations.
- **Density:** σ ∈ {1e-3, 3e-3, 1e-2}, 20 draws, loss condition.
- **Entropy and ECE:** 2,000 held-out task solutions (`Final answer:`), teacher-forced.
- **Spectra:** means over the 211 two-dimensional weight matrices.

Source: `results/stage3/track-s/measure-s-r2/measure_{A,B,Cx,Dx,interp}.json` (one process per model; every measure is seeded).

| Model | loss (measurement tokens) | Hessian trace | λ_max | density σ 1e-3 / 3e-3 / 1e-2 | task-token entropy | ECE | top singular value / stable rank / effective rank |
| --- | ---: | ---: | ---: | --- | ---: | ---: | --- |
| A_S (no cooldown) | 2.4605 | 1,006.4 ± 18.0 | 118.61 | 1.0 / 1.0 / 1.0 | 0.0457 | 0.0019 | 33.96 / 65.4 / 391 |
| **B_S (linear cooldown)** | **2.3834** | **1,070.6 ± 18.5** | **116.22** | 1.0 / 1.0 / 1.0 | **0.0031** | 0.0004 | 33.71 / 65.6 / 392 |
| *Cx (exploratory: C_S-r2 snapshot, 452M tokens)* | *2.4833* | *933.2 ± 16.9* | *131.65* | *1.0 / 1.0 / 1.0* | *0.0070* | *0.0004* | *33.94 / 65.9 / 393* |
| *Dx (exploratory: merge of 16 C_S-r2 snapshots)* | *2.3865* | *801.4 ± 15.7* | *119.43* | *1.0 / 1.0 / 1.0* | *0.0052* | *0.0010* | *33.90 / 65.4 / 391* |

**Interpolation:** 11 points on the straight line between the weights, on the same tokens. **There is no barrier on either path**: the loss never rises above the chord.
- **A_S → B_S:** distance 593. The loss bottoms out at α = 0.8 (2.375), below both ends.
- **Cx → B_S:** distance 483. The loss falls monotonically to B_S.

**Reading (descriptive; one seed; Cx and Dx are not pre-registered arms):**
- **Sharpness. The cooldown sharpens the 135M model much less than the 81M Track N model.**
  - B_S's trace is 6.4% above A_S's. The difference, 64, is ≈ 2.5× the combined standard error. In Track N it was +33–35% on every seed.
  - B_S's λ_max is 2% *below* A_S's. In Track N it was 12–32% above.
- **Confidence. The cooldown cuts task-token entropy 15×** (0.0457 → 0.0031), against 3–5× in Track N. ECE also falls (0.0019 → 0.0004).
- **The merge Dx is the flattest model by trace** (801, 20% below A_S and 25% below B_S), at almost B_S's loss (2.3865 vs 2.3834). That is the same pattern as Track N, where the merge D had the lowest trace of all 10 arms.
- **Cx (constant LR, fewer tokens)** has a lower trace than A_S, but the highest λ_max (131.7). Its run became unstable ≈ 30 steps later.
- **Not informative here:**
  - Solution density is 1.0 for every model and σ (saturated, as in Track N; the wider σ were not run for Track S).
  - The weight spectra are the same for all four within 1%.
- **Against RL, no correlation is computed** (four models, one seed, two of them exploratory). As in Track N, Δ follows the starting pass@1: A_S starts at 0.21 and gains +0.67/+0.69, while B_S, Cx and Dx start at 0.90–0.95 and gain +0.03–0.08. Dx and Cx are the flattest by trace but gain little.

**How it ran (recorded):**
- **Attempt 1** (10:44 IST, alone on the GPU) measured A_S and B_S, then Cx's trace. A Spot eviction at ≈ 12:36 cut it.
  - **My error:** its script had a 2-hour `timeout`, and one model takes ≈ 38 min. It would have been cut before Dx anyway.
  - The log is kept as `stdout.attempt1.txt`. Its A_S and B_S numbers equal the final ones to every printed digit.
- **Re-run:** one process per model plus one for the interpolation, with no time cap; each finished model is kept across evictions.
  - The pieces first ran in parallel. The GPU time-slices processes, so that gave no speed-up. From 13:28 they ran one at a time.
  - A Spot eviction at 14:41 IST came 5 min after B_S finished. The laptop running the watchers rebooted at ≈ 14:54, so the A100 was restarted by hand at 14:57.
  - Cx and Dx then ran to the end (16:15).
- **GPU time:** ≈ 38 min per model alone on the A100, and 16 min for the interpolation.

**The human's call:** adopt Cx/Dx (dated amendment) or record Track S as A_S/B_S only.
