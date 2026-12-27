# Stage 3 — Arms (Track N, nano 50M) and the G1 gate

All numbers are the **final full validation** (every token of `val_mix`, 19,979,190 tokens; `val_fwe`, 4,994,286
tokens) written by `train/pretrain.py` (`"final": true, "full": true` in each `eval.jsonl`) and, for D, by
`train/merge.py` (`merge.json`). Arms branch from the seed's stable checkpoint at 0.8B tokens and differ from it only
in the LR schedule (checked by `configs/audit_track_n.py` and refused otherwise by `pretrain.train`).

## G1 gate: **PASSED** (three seeds, 2026-12-27 09:55 IST)

![G1 across seeds](fig/stage3_g1.png)

Rule (EXPERIMENT_SPEC.md §5): B's validation loss must be below C's by at least 3× the seed-to-seed std of C's val
loss, and below A's. Seeds 0, 1 and 2 (seed = data order), full val_mix:

| Arm | seed 0 | seed 1 | seed 2 | mean ± seed std (val_mix) | val_fwe mean ± std |
| --- | ---: | ---: | ---: | ---: | ---: |
| A stable (0.8B) | 3.2679 | 3.2633 | 3.2719 | **3.2677 ± 0.0043** | 3.4999 ± 0.0056 |
| B linear decay | 3.0836 | 3.0782 | 3.0872 | **3.0830 ± 0.0045** | 3.3027 ± 0.0044 |
| B′ 1-sqrt decay | 3.0798 | 3.0742 | 3.0834 | **3.0791 ± 0.0046** | 3.2985 ± 0.0045 |
| F decay to 0.1× | 3.0892 | 3.0837 | 3.0927 | **3.0885 ± 0.0045** | 3.3086 ± 0.0043 |
| C constant | 3.2375 | 3.2340 | 3.2413 | **3.2376 ± 0.0037** | 3.4682 ± 0.0033 |
| D merge of C | 3.1035 | 3.0980 | 3.1072 | **3.1029 ± 0.0046** | 3.3237 ± 0.0046 |

- C − B per seed: 0.1538, 0.1557, 0.1541 nats; std of C over seeds **0.0037**; 3× std =
  0.0110. The smallest gap is 42× C's std. B < A on every seed. **G1 passes; RL may start.**
- The gap is almost seed-independent (std of C − B over seeds 0.0010), so per-seed pairing is much tighter than the
  arm std suggests.
- **Decay shape barely matters at this scale**: 1-sqrt (B′) is 0.004 below linear (B) on every seed; decaying only to
  0.1× (F) costs 0.006. **The merge D gets 87% of the way from C to B** (mean D − B = 0.0199; H5's "within
  20% of the gap" holds on all three seeds) without lowering the LR.

## Cooldown length (E arms, seed 0)

![Dose-response](fig/stage3_dose_seed0.png)

| Arm | share of T decaying | val_mix | gain over C | share of B's gain | val_fwe |
| --- | ---: | ---: | ---: | ---: | ---: |
| C | 0% | 3.2375 | 0.0000 | 0% | 3.4677 |
| E05 | 5% | 3.1725 | 0.0650 | 42% | 3.3985 |
| E10 | 10% | 3.1498 | 0.0877 | 57% | 3.3742 |
| E25 | 25% | 3.1207 | 0.1168 | 76% | 3.3429 |
| E50 | 50% | 3.1003 | 0.1371 | 89% | 3.3211 |
| B | 100% | 3.0836 | 0.1538 | 100% | 3.3032 |

The first 5% of decay buys 42% of the full gain and 10% buys 57%: most of a cooldown's loss drop comes in its last
few thousand steps, as in the WSD literature. The E arms on seeds 1 and 2 are still training (pods `seed1`, `seed2`).

## Pre-RL task skill (calibration, seed 0)

![Pre-RL pass@k](fig/stage3_prerl_passk_seed0.png)

The pre-registered calibration on arm A picked **3-digit multiplication and 8-item sorting** (A: pass@1 0.23 / 0.26,
pass@32 0.81 / 0.69, inside the band pass@1 0.10–0.40 and pass@32 0.60–0.90). That task config is frozen for all of
Stage 4: `configs/stage4/task_config_track_n.json`. On the same cells B starts at pass@1 **0.60 / 0.78** and C at
0.35 / 0.43. **Before RL, the cooldown arm is the strongest on the RL tasks**, so H2 will be read on the gain Δ and on
the final pass@1, as pre-registered, not on the starting point. Per-cell numbers: `results/stage3/calib-n-s0/<arm>/calibration.csv`
(16 problems × 32 samples per cell, about ±0.05 of sampling noise). D's sweep hit its 20-minute cap; its pass@k comes
from the step-0 eval of its RL run.

## Pre-RL measurements (seed 0, partial)

From `results/stage3/measure-n-s0/measure.json`, on 8 fixed val_mix batches × 16 sequences (131k tokens):

| Arm | Hutchinson tr(H) (20 probes) | λ_max (20 power iters) | task-token entropy (nats) | ECE |
| --- | ---: | ---: | ---: | ---: |
| A | 1018 ± 5 | 8.20 | 0.0201 | 0.0018 |
| B | **1356 ± 6** | **9.19** | 0.0052 | 0.0007 |
| C | 1011 ± 5 | — | — | — |

- **The cooldown makes the model sharper**: B's Hessian trace is 33% above A and C, λ_max 12% above A. This is the
  direction of arXiv:2604.13627 (LR decay increases sharpness). Seed 0 only.
- **Solution density is saturated and cannot separate the arms.** At the pre-registered σ ∈ {1e-3, 3e-3, 1e-2}, the
  largest loss increase over 20 draws is 0.0017 nats (A) / 0.0018 (B) against the 0.105-nat threshold, so every arm
  reads 1.0. Also, the implementation checks only val loss; the spec's second condition (≥ 90% of task pass@1) is not
  implemented. **Not changed**: widening σ changes a pre-registered rule, so it waits for the human (STATUS.md → Decisions needed).
- **Incomplete:** the measurement step was capped at 3 minutes per model, but one model takes about 12 minutes on a
  4090 (trace 282 s, λ_max 250 s, density 140 s). So A and B are complete, C has its trace only, and the other seven
  arms are missing. Seeds 1 and 2 have the same cap and will measure A, B and part of C. The rest needs about 12 GPU-minutes per model.

## Seed 0 (pod `seed0-a`, finished 2026-12-27 01:09 UTC)

![Seed-0 arms](fig/stage3_arms_seed0.png)

| Arm | Schedule from 0.8B | Tokens | Non-finite steps | val_mix (full) | val_fwe (full) |
| --- | --- | ---: | ---: | ---: | ---: |
| A | (none: the stable checkpoint) | 0.8B | 0 | 3.268 | 3.501 |
| **B** | linear decay 2e-3 → 0 over 0.2B | 1.0B | 0 | **3.084** | **3.303** |
| C | constant 2e-3 | 1.0B | 0 | 3.237 | 3.468 |
| D | uniform merge of C's 20 snapshots (810M … 1,000M) | 1.0B | — | 3.103 | 3.324 |

Sources: `results/stage2/n-s0-stable/eval.jsonl`, `results/stage3/n-s0-{B,C}/eval.jsonl`,
`results/stage3/n-s0-D/merge.json`.

- **Cooldown gap (B − C): −0.154 nats on val_mix (−4.8%), −0.165 on val_fwe.** B − A = −0.184.
- **Merge (H5, preliminary):** D − B = +0.019 nats, i.e. D recovers 88% of the B–C gap without any extra training.
  H5's criterion is "D within 20% of the B–C gap of B" (20% × 0.154 = 0.031): met on seed 0.
- **G1** compares the B–C gap with the seed-to-seed std of the arms, so it is **not decided on one seed**. For scale
  only: the 100M-token sweep's two seeds at 1e-3 differed by 0.9% (0.036 nats); the seed-0 gap is about 4× that.
  Seeds 1 and 2 (pods `seed1`, `seed2`) decide it.

![Seed-0 merge](fig/stage3_merge_seed0.png)

The merge figure uses the cheap periodic eval (20 fixed batches) for every C snapshot and for the running merge; that
estimator reads ~0.05 nats higher than the full validation (C's last snapshot: 3.289 on 20 batches vs 3.237 full), so
only the full-validation numbers above are compared across arms.
