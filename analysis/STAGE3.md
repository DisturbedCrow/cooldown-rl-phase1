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

## Cooldown length (E arms, three seeds, 2026-12-27 12:15 IST)

![Dose-response, three seeds](fig/stage3_dose.png)

| Arm | share of T decaying | seed 0 | seed 1 | seed 2 | val_mix mean ± seed std | share of B's gain (s0/s1/s2) | val_fwe mean |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| C | 0% | 3.2375 | 3.2340 | 3.2413 | 3.2376 ± 0.0037 | 0% | 3.4682 |
| E05 | 5% | 3.1725 | 3.1669 | 3.1751 | 3.1715 ± 0.0042 | 42/43/43% | 3.3978 |
| E10 | 10% | 3.1498 | 3.1444 | 3.1531 | 3.1491 ± 0.0044 | 57/58/57% | 3.3738 |
| E25 | 25% | 3.1207 | 3.1154 | 3.1243 | 3.1201 ± 0.0044 | 76/76/76% | 3.3425 |
| E50 | 50% | 3.1003 | 3.0951 | 3.1039 | 3.0998 ± 0.0045 | 89/89/89% | 3.3207 |
| B | 100% | 3.0836 | 3.0782 | 3.0872 | 3.0830 ± 0.0045 | 100% | 3.3027 |

- The first 5% of decay buys 42–43% of the full gain, 10% buys 57–58%, 25% buys 76%, 50% buys 89%. The curve is
  concave: most of a cooldown's loss drop comes early in the decay, as in the WSD literature.
- **The shares agree across seeds to within one percentage point.** The seeds shift every arm's loss together
  (seed 1 is about 0.005 lower and seed 2 about 0.004 higher than seed 0 on every arm), so the dose-response shape is
  much more precise than any single loss.
- This gives Stage 4 a graded "cooldown dose" axis: if H1 holds, RL gain should fall monotonically from C through
  E05…E50 to B.
- Seed-0-only figure (kept for the record): `fig/stage3_dose_seed0.png`.

## Pre-RL task skill (calibration, seed 0)

![Pre-RL pass@k](fig/stage3_prerl_passk_seed0.png)

The pre-registered calibration on arm A picked **3-digit multiplication and 8-item sorting** (A: pass@1 0.23 / 0.26,
pass@32 0.81 / 0.69, inside the band pass@1 0.10–0.40 and pass@32 0.60–0.90). That task config is frozen for all of
Stage 4: `configs/stage4/task_config_track_n.json`. On the same cells B starts at pass@1 **0.60 / 0.78** and C at
0.35 / 0.43. **Before RL, the cooldown arm is the strongest on the RL tasks**, so H2 will be read on the gain Δ and on
the final pass@1, as pre-registered, not on the starting point. Per-cell numbers: `results/stage3/calib-n-s0/<arm>/calibration.csv`
(16 problems × 32 samples per cell, about ±0.05 of sampling noise). D's sweep hit its 20-minute cap; its pass@k comes
from the step-0 eval of its RL run.

## Pre-RL measurements (three seeds, partial)

From `results/stage3/measure-n-s<k>/measure.json`, on 8 fixed val_mix batches × 16 sequences (131k tokens). The
Hessian trace uses 20 Hutchinson probes (± is the standard error); λ_max uses 20 power iterations. Entropy and ECE are
over 2,000 held-out task solutions (137k tokens), teacher-forced:

| Arm | tr(H) s0 / s1 / s2 | λ_max s0 / s1 / s2 | task-token entropy s0 / s1 / s2 | ECE s0 / s1 / s2 |
| --- | --- | --- | --- | --- |
| A | 1018 ± 5 / 997 ± 5 / 980 ± 3 | 8.20 / 7.34 / 6.85 | 0.020 / 0.022 / 0.025 | 0.0018 / 0.0011 / 0.0022 |
| B | **1356 ± 6 / 1345 ± 7 / 1300 ± 4** | **9.19 / 9.72 / 7.93** | 0.005 / 0.005 / 0.008 | 0.0007 / 0.0007 / 0.0011 |
| C | 1011 ± 5 / — / 974 ± 3 | — | — | — |

- **The cooldown makes the model sharper, on every seed**: B's Hessian trace is 33% / 35% / 33% above A, and λ_max is
  12% / 32% / 16% above A. C, trained just as long at the peak LR, is as flat as A (−0.6% on both seeds measured), so
  the sharpening comes from lowering the LR, not from the extra 0.2B tokens. This is the direction of arXiv:2604.13627
  (LR decay increases sharpness), and the opposite of a naive "cooldown finds a flatter basin" story.
- **B is far more confident on the task tokens:** 3.3–4.5× lower next-token entropy than A on every seed, with lower ECE
  (both arms are well calibrated). Low entropy before RL means less exploration in GRPO's samples. This is one
  mechanism H1 predicts, to be checked against Stage 4's sample diversity.
- **Solution density is saturated and cannot separate the arms.** At the pre-registered σ ∈ {1e-3, 3e-3, 1e-2}, the
  largest loss increase over 20 draws is 0.0017 nats (A) / 0.0018 (B) on seed 0 against the 0.105-nat threshold, so
  every arm reads 1.0 on every seed. Also, the implementation checks only val loss; the spec's second condition
  (≥ 90% of task pass@1) is not implemented. **Not changed**: widening σ changes a pre-registered rule, so it waits
  for the human (STATUS.md → Decisions needed).
- **Incomplete (my error):** the measurement step was capped at 3 minutes per model, but one model takes about
  12 minutes on a 4090 (trace 282 s, λ_max 250 s, density 140 s). On every seed A and B are complete. C has its trace
  on seeds 0 and 2 only, and the other seven arms (Bp, F, D, E05–E50) are missing. Finishing needs about 12 GPU-minutes
  per model (about 5 GPU-hours for all three seeds; the weights are in the public Kaggle datasets, so a T4 can do it).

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

## Pre-RL measurements of all 30 models (pod M + Colab, 2026-12-27 21:45 IST)

**Sources** ([`results/stage3/measures_all.json`](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/results/stage3/measures_all.json), `analysis/measures_table.py`):
- **Launch pods:** A, B, and C's trace.
- **Colab:** C's λ_max and entropy (micro-batch 2).
- **Pod M:** the other 21 models, at micro-batch 4.

**Consistency check: all five quantities agree** between Colab and pod M on seed-1 C (`measure_consistency.json`).

Values are listed as seed 0 / seed 1 / seed 2.

| arm | Hessian trace | λ_max | task-token entropy |
| --- | --- | --- | --- |
| A | 1018 / 997 / 980 | 8.20 / 7.34 / 6.85 | 0.0201 / 0.0223 / 0.0251 |
| C | 1011 / 998 / 974 | 8.03 / 8.07 / 6.94 | 0.0126 / 0.0158 / 0.0169 |
| E05 | 1035 / 1030 / 993 | 7.90 / 8.21 / 6.64 | 0.0090 / 0.0086 / 0.0103 |
| E10 | 1056 / 1053 / 1016 | 7.97 / 8.43 / 6.71 | 0.0070 / 0.0067 / 0.0096 |
| E25 | 1118 / 1113 / 1070 | 8.12 / 8.69 / 6.90 | 0.0061 / 0.0056 / 0.0076 |
| E50 | 1205 / 1199 / 1151 | 8.53 / 9.10 / 7.21 | 0.0056 / 0.0052 / 0.0079 |
| D | 893 / 885 / 865 | 7.70 / 7.45 / 6.59 | 0.0059 / 0.0053 / 0.0078 |
| F | 1362 / 1361 / 1314 | 9.22 / 9.73 / 8.23 | 0.0057 / 0.0053 / 0.0078 |
| B′ | 1395 / 1382 / 1336 | 9.48 / 9.87 / 8.33 | 0.0053 / 0.0049 / 0.0076 |
| B | 1356 / 1345 / 1300 | 9.19 / 9.72 / 7.93 | 0.0052 / 0.0050 / 0.0076 |

![All 30 models](https://raw.githubusercontent.com/DisturbedCrow/cooldown-rl-phase1/master/analysis/fig/stage3_measures_all.png)

- **Trace rises with cooldown length on every seed:** E05 < E10 < E25 < E50 < B. F and B′ are as sharp as B.
- **The merge D has the lowest trace of all 10 arms on every seed:** 893 / 885 / 865, against A's 1018 / 997 / 980. C is as flat as A.
- **Entropy:** every decayed arm, and D, sits at ≈ 0.005–0.010, against A's 0.020–0.025 and C's 0.013–0.017.

### Solution density (D1 amendment)

At the pre-registered σ ∈ {1e-3, 3e-3, 1e-2}, density is **1.0 for every model, every σ and both conditions**. Task pass@1 never dropped below 90% of the clean value, so the pre-registered density carries no ranking information. As the amendment states in advance, H3 then uses trace, λ_max and entropy only.

At the wider σ (10 draws; **exploratory**; all three wider σ reported), shown as loss / task / both, each per seed:

| arm | σ 0.03 loss | task | both | σ 0.1 loss | task | both |
| --- | --- | --- | --- | --- | --- | --- |
| A | 1.0 / 1.0 / 1.0 | 0.9 / 0.9 / 0.6 | 0.9 / 0.9 / 0.6 | 0.6 / 0.7 / 0.8 | 0.0 / 0.1 / 0.1 | 0.0 / 0.0 / 0.1 |
| C | 1.0 / 1.0 / 1.0 | 1.0 / 0.9 / 0.9 | 1.0 / 0.9 / 0.9 | 0.6 / 0.7 / 0.8 | 0.3 / 0.2 / 0.0 | 0.2 / 0.2 / 0.0 |
| D | 1.0 / 1.0 / 1.0 | 1.0 / 1.0 / 1.0 | 1.0 / 1.0 / 1.0 | 0.9 / 0.8 / 0.9 | 0.9 / 0.9 / 0.9 | 0.8 / 0.7 / 0.8 |
| B | 1.0 / 1.0 / 1.0 | 1.0 / 1.0 / 1.0 | 1.0 / 1.0 / 1.0 | 0.4 / 0.4 / 0.4 | 0.1 / 0.4 / 0.2 | 0.1 / 0.2 / 0.0 |

At σ = 0.3, every model reads 0.0.

**At σ = 0.1:**
- **Loss condition alone:** A and C are more robust (0.6–0.8 of draws keep the loss) than B (0.4), consistent with B being sharper.
- **Task condition:** A is the most fragile (0.0–0.1). Its task accuracy is lower to begin with, and a 10% relative drop is easier to hit.
- **The merge D is the most robust on both** (0.7–0.9).

### Interpolation (Q3, pod M)

Per seed, 11 points between the models, on the 8 × 16 × 1024 val_mix tokens:
- **No barrier on any path.** Every A→B and C→B path lies on or below its straight chord (barrier 0.0000 on all 6).
- **Minimum near α = 0.9.** The lowest loss sits about 0.002 nats below B itself (seed 0: 3.1794 for A→B and 3.1790 for C→B, against B's 3.1812).
- **Distances:** B is 31.0% of ‖θ_A‖ away from A, and 30.7% of ‖θ_C‖ away from C.

![Interpolation](https://raw.githubusercontent.com/DisturbedCrow/cooldown-rl-phase1/master/analysis/fig/stage3_interp.png)

