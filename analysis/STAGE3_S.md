# Track S (SmolLM2-135M re-warm, one seed): Stage 3 arms and pre-RL numbers

*Updated 2026-12-28 08:10 IST.*
- **What is final:** the re-warm (A_S), B_S, attempt 1 of C_S and the calibration of A_S and B_S.
- **Pending:** C_S-r2 (the pre-registered re-run, `configs/stage3/TRACK_S_C_RERUN.md`), D_S-r2, the measurements and Track S RL. Their sections fill in when they finish.

## The arms

| Arm | Schedule from the re-warm (52.4M tokens) | Tokens | Non-finite steps | val_mix (full) | Where |
| --- | --- | ---: | ---: | ---: | --- |
| A_S | none: the end of the 200-step re-warm from SmolLM2-135M pre-decay | 52.4M | 0 | 2.396 | pod S (4090) |
| **B_S** | linear decay 3e-3 → 0 | 552.6M | 0 | **2.315** | pod S (4090) |
| C_S, attempt 1 | constant 3e-3 | 552.6M | **1,000** (NaN from step 1,109) | NaN | pod S (4090) |
| D_S, attempt 1 | uniform merge of attempt 1's 20 snapshots | — | — | NaN (NaN snapshots) | pod S |
| **C_S-r2** | constant 3e-3, s-C's exact job | stopped at 519.8M (step 1,982 of 2,108) | 9 | — (**stopped by clause 2**: loss 3.35 > 1.5 × 2.196) | Azure A100 |
| D_S-r2 | merge of C_S-r2's 20 snapshots | — | — | not built (C_S-r2 did not finish) | — |
| *Dx (exploratory)* | *merge of C_S-r2's 16 snapshots 77.4M–452.4M (before its instability)* | *≤ 452.4M* | — | *2.319* | *Azure A100* |

Sources: `results/stage3/track-s/{s-stable,s-B,s-C,s-D}/`.

- **Cooldown effect on loss:** B_S − A_S = −0.081 nats on val_mix (full validation).
- **C_S attempt 1:**
  - The loss was finite up to step 1,108. Grad-norm reached 1.13 at step 1,107 (typical 0.1–0.25).
  - From step 1,109 the loss was NaN, and it stayed NaN to the end: the early-stop watch covered stable-phase runs only.
  - Cost: part of pod S (≈ $3.77 for the whole pod).
- **C_S-r2 so far:**
  - It shares s-C's seed, data order and branch point, on a different GPU.
  - It tracked attempt 1 closely early on: step 280 loss 2.3804 on both, step 320 2.3084 vs 2.3078.
  - It **passed step 1,109 without diverging** (loss 2.391 there). It has had 1 non-finite step (591), which the GradScaler skipped.
  - So attempt 1's divergence was not deterministic in the recipe. Whether C_S-r2 stays finite to the end is read when it finishes.

## Pre-RL pass@k on the frozen Track S RL tasks

The task config was frozen by the calibration of A_S (`configs/stage4/task_config_track_s.json`): add 3 + sub 2 + sort 7, answer marker `Final answer:`. The values below are pod S's calibration sweep (val split, 16 problems × 32 samples, T = 1).

| Cell | A_S pass@1 | A_S pass@32 | B_S pass@1 | B_S pass@32 |
| --- | ---: | ---: | ---: | ---: |
| add 3 | 0.307 | 0.750 | 0.988 | 1.000 |
| sub 2 | 0.158 | 0.625 | 0.971 | 1.000 |
| sort 7 | 0.119 | 0.750 | 0.955 | 1.000 |

**B_S is at the ceiling** on the cells chosen for A_S: its pass@1 is 0.955–0.988. This is the same headroom problem that motivated X1 in Track N. Track S RL on B_S therefore has almost no room to gain, so its Δ cannot be read as a sharpness effect.

## Still pending

- C_S-r2 final val_mix, non-finite steps, stability verdict; D_S-r2 val_mix.
- Measurements of A_S, B_S, C_S-r2 and D_S-r2. Pod S's measurement run ran out of GPU memory; it is re-run on the A100 with pod S's arguments, into `measure-s-r2`.
- Track S RL: A_S, B_S, C_S-r2, D_S-r2 × the two Track N picks, all on the A100's GRPO slots.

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
| A @ 1e-5 | 0.208 | 0.873 | +0.665 |
| A @ 3e-5 | 0.209 | 0.899 | +0.690 |
| B @ 1e-5 | 0.948 | 0.982 | +0.034 |
| B @ 3e-5 | 0.948 | 0.973 | +0.026 |

- **A_S gains a lot but ends below B_S.** B_S starts at the ceiling (0.948) and ends at 0.97–0.98.
- At the picks, **A_S − B_S = -0.083**: the same sign as Track N's A − B (−0.067). This is one seed, with B_S's headroom ≈ 0.05.
- Exploratory Cx and Dx RL (both picks) are running and are added here when done.

### Exploratory Cx, Dx: pre-RL pass@1 / pass@32 on the frozen cells (same calibration grid as pod S)

| Model | add 3 | sub 2 | sort 7 |
| --- | --- | --- | --- |
| *Cx (exploratory)* | 0.984 / 1.000 | 0.881 / 1.000 | 0.865 / 1.000 |
| *Dx (exploratory)* | 0.996 / 1.000 | 0.994 / 1.000 | 0.820 / 1.000 |

Like B_S, both are near the ceiling (pass@1 0.82–0.996). Track S RL on them has as little room as on B_S. Source: `results/stage3/track-s/calib-s-r2/`.
