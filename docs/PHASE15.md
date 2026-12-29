# Phase 1.5 — closing the reviewer's holes before a bigger model

*Built 2026-12-29 23:29 IST by `tools/build_phase15.py` from [the decision log](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/results/phase15/decisions.jsonl), the analysis tables in [analysis/phase15/](https://github.com/DisturbedCrow/cooldown-rl-phase1/tree/master/analysis/phase15) and [the pre-registration](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/configs/phase15/PREREG.md). No number below is typed by hand.*

## Verdict

**NO-GO** — G3 failed (Decision: NO-GO if G3 fails or G6 fails).

| gate | decided (IST) | outcome |
| --- | --- | --- |
| G2 | — | not decided yet |
| G3 | 2026-12-29 08:47 | G3 FAIL: B's extra forgetting at matched accuracy is not > 2 paired-seed sd |
| G4 | 2026-12-29 12:20 | G4 PASS: final pass@1 explained by pre-RL pass@64 for every arm (head-start reading stands) |
| G5 | 2026-12-29 06:15 | not evaluable at 81M: R4 kept no OOD kind, so no OOD RL (A17) |
| G6 | 2026-12-29 05:10 | G6 pass: Phase 1 CIs stand; decomposition reported |

## Other decision rules (latest application of each)

| rule | time (IST) | outcome |
| --- | --- | --- |
| R1 (exploratory: Phase 1 300-step curves, PREREG A3.3) | 2026-12-29 01:26 | continue: another 300 steps |
| R3 | 2026-12-29 09:09 | keep the pick; it is interior |
| R3 (C, bound) | 2026-12-29 04:11 | keep the pick; it is interior (determined: holds for any seed-2 value; formal R3 when seed 2 lands) |
| R7 | 2026-12-29 05:10 | G6 pass: Phase 1 CIs stand; decomposition reported |
| R3 (D, partial bound) | 2026-12-29 05:59 | 1e-4 cannot win for any seed-1 value; 'keep 3e-5' unless seed 1 reaches 0.935 (no D run has); downstream D LRs use 3e-5, formal R3 when seed 1 lands |
| R4 (W4 OOD freeze) | 2026-12-29 06:15 | R4 kept 0 of 5 kinds: no size has A's pass@64 >= 0.10 (pass@1 <= 0.008 everywhere; 50-70% of samples hit 256 tokens without the marker). No frozen OOD config; W |
| R1 | 2026-12-29 12:19 | stop: saturated |
| R8 | 2026-12-29 08:47 | picks: A 0.0001 (1e-4 wins: 3e-4 is added once), B 3e-05 (interior), C 3e-05 (interior), D 3e-05 (interior) |
| R8 (update: A's three 3e-4 runs in) | 2026-12-29 10:02 | picks: A 0.0001 (interior), B 3e-05 (interior), C 3e-05 (interior), D 3e-05 (interior) |
| A18 probe (exploratory; cannot change G3) | 2026-12-29 11:45 | not reproduced at 81M up to the largest |dtheta| reached |
| A18.3 G3 statistics on W4 OOD SFT (exploratory) | 2026-12-29 11:46 | no excess forgetting for B on OOD either (B - C -0.0002 +- 0.0025 at matched accuracy) at moves of KL ~2, |dtheta| ~10; B's gain +0.027 +- 0.022 |
| R2 (W3c set 1, all boundaries; applied after the runs, A20) | 2026-12-29 12:20 | no collapse: no rescue |
| Mediation (A5.15/A9.3) | 2026-12-29 19:39 | LR 3e-05: dose rho +0.42 (p 0.09), given pass@1 -0.51 (p 0.04), given pass@64 -0.14 (p 0.60); LR 1e-05: dose rho +0.83 (p 0.00), given pass@1 -0.05 (p 0.85), gi |

## W1 — forgetting, coverage and KL after RL (gate G2)

*Not written yet (its runs are still running).*

## W2 — the SFT contrast (gate G3)

Seed mean ± sd over seeds 0–2; Δ = value at step 300 − step 0; forgetting = Δ val_fwe (nats).

| arm | LR | pass1@300 | gain | Δ val_fwe | Δ val_mix | KL@300 | ‖Δθ‖@300 |
|---|---|---|---|---|---|---|---|
| A | 1e-05 | 0.718 ± 0.037 | 0.506 | 0.0006 ± 0.0005 | 0.0003 | 0.0178 | 2.26 |
| A | 3e-05 | 0.786 ± 0.031 | 0.574 | 0.0018 ± 0.0007 | 0.0012 | 0.0200 | 4.30 |
| A | 1e-04 **(R8)** | 0.802 ± 0.011 | 0.589 | 0.0073 ± 0.0017 | 0.0065 | 0.0218 | 9.19 |
| A | 3e-04 | 0.681 ± 0.076 | 0.469 | 0.0251 ± 0.0040 | 0.0322 | 0.0251 | 21.80 |
| B | 1e-05 | 0.844 ± 0.021 | 0.120 | 0.0005 ± 0.0000 | 0.0005 | 0.0018 | 1.46 |
| B | 3e-05 **(R8)** | 0.861 ± 0.003 | 0.137 | 0.0020 ± 0.0001 | 0.0020 | 0.0025 | 3.14 |
| B | 1e-04 | 0.814 ± 0.016 | 0.090 | 0.0099 ± 0.0007 | 0.0097 | 0.0040 | 7.26 |
| C | 1e-05 | 0.779 ± 0.019 | 0.433 | 0.0007 ± 0.0002 | 0.0004 | 0.0126 | 2.09 |
| C | 3e-05 **(R8)** | 0.833 ± 0.009 | 0.487 | 0.0020 ± 0.0004 | 0.0015 | 0.0145 | 3.99 |
| C | 1e-04 | 0.830 ± 0.018 | 0.485 | 0.0071 ± 0.0022 | 0.0065 | 0.0160 | 8.80 |
| D | 1e-05 | 0.820 ± 0.021 | 0.178 | 0.0000 ± 0.0002 | -0.0000 | 0.0029 | 1.75 |
| D | 3e-05 **(R8)** | 0.848 ± 0.009 | 0.205 | 0.0010 ± 0.0002 | 0.0008 | 0.0040 | 3.56 |
| D | 1e-04 | 0.823 ± 0.006 | 0.180 | 0.0073 ± 0.0005 | 0.0066 | 0.0049 | 8.27 |

### R8 picks

- A: 1e-04 (interior); seed means 1e-05 0.718, 3e-05 0.786, 1e-04 0.802, 3e-04 0.681
- B: 3e-05 (interior); seed means 1e-05 0.844, 3e-05 0.861, 1e-04 0.814
- C: 3e-05 (interior); seed means 1e-05 0.779, 3e-05 0.833, 1e-04 0.830
- D: 3e-05 (interior); seed means 1e-05 0.820, 3e-05 0.848, 1e-04 0.823

### G3

- a* per seed: 0.827, 0.843, 0.828
- forgetting B − C at matched accuracy: per seed -0.00079, -0.00110, -0.00090; mean -0.00093, sd 0.00015 (needs mean > 2 sd: False)
- secondary, matched steps (300): mean 0.00003, sd 0.00035
- gain B − C: per seed -0.308, -0.391, -0.351; mean -0.350, 95% CI [-0.453, -0.246] (≤ 0 or within noise: True)

**G3 FAIL: B's extra forgetting at matched accuracy is not > 2 paired-seed sd**

## W3c — RL to saturation (gate G4)

Saturation step S* = 1500 (R1 stop).

| arm | pre-RL pass@64 | pass@1 at S* (mean ± sd) | residual | band (1.5 sd) | within |
|---|---|---|---|---|---|
| A | 0.824 | 0.898 ± 0.016 | -0.0096 | 0.0236 | True |
| B | 0.993 | 0.915 ± 0.013 | -0.0053 | 0.0192 | True |
| C | 0.889 | 0.921 ± 0.018 | +0.0113 | 0.0269 | True |

Fit: logit(y) = 2.211 + 0.048 · logit(p̃). B − A +0.017, C − A +0.023, B − C -0.006 at S*.

R2: 45 run-boundary checks, 0 collapsed.

**G4 PASS: final pass@1 explained by pre-RL pass@64 for every arm (head-start reading stands)**

## W5 — off-policy updates

Rule (A5.5): the prediction holds iff on all 3 seeds B's Δ val_fwe rises from k = 1 to k = 4, (B − A)'s pass@1 at step 300 falls, and A's forgetting changes by less than B's. Source: `results/phase15/w5/w5_table.json` (`python -m analysis.phase15.w5`).

| seed | A pass@1 k1 → k4 | B pass@1 k1 → k4 | B − A k1 → k4 | A Δ val_fwe k1 → k4 | B Δ val_fwe k1 → k4 | holds |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 0.786 → 0.807 | 0.849 → 0.857 | — → — | — → +0.1477 | — → +0.0107 | — |
| 1 | 0.800 → 0.823 | 0.854 → 0.868 | — → — | — → +0.1602 | — → +0.0161 | — |
| 2 | 0.742 → 0.749 | 0.827 → 0.856 | — → — | — → +0.1357 | — → +0.0139 | — |

**Outcome:** incomplete: s0, s1, s2

## W6 — equivalence on six pretraining seeds (R5)

C − B at Set 1's saturation step (1500); D − B at step 300 (A6.1). Source: `results/phase15/r5/r5_table.json` (`python -m analysis.phase15.r5`).

Seeds 0–2 pair W3c's B (Azure T4) with Phase 1's D (wave 2) for D − B: two platforms, whose hardware difference G6 measured at ≤ 0.003. R7 passed, so the CIs are the paired ones.

| contrast | step | n | per-seed differences | mean | sd | 90% CI | outcome |
| --- | --- | --- | --- | --- | --- | --- | --- |
| C-B | 1500 | 4 | s0 -0.006, s1 +0.012, s2 +0.012, s3 +0.026 | +0.0112 | 0.0133 | [-0.0045, +0.0268] | underpowered at n = 4 (no verdict; R5 is read once at n = 6) |
| D-B | 300 | 4 | s0 -0.016, s1 -0.001, s2 +0.013, s3 -0.004 | -0.0021 | 0.0121 | [-0.0164, +0.0122] | underpowered at n = 4 (no verdict; R5 is read once at n = 6) |

## Dose mediation

Partial Spearman of final pass@1 (step 300) with the cooldown fraction, given pre-RL pass@1 (step 0) or pre-RL pass@64. Source: `results/phase15/mediation/mediation.json` (`python -m analysis.phase15.mediation`).

| RL LR | n | ρ(dose, final) | partial ρ given pass@1 | partial ρ given pass@64 |
| --- | --- | --- | --- | --- |
| 3e-05 | 18 | +0.42 (p = 0.09) | -0.51 (p = 0.04) | -0.14 (p = 0.60) |
| 1e-05 | 18 | +0.83 (p = 0.00) | -0.05 (p = 0.85) | +0.59 (p = 0.01) |

Reading: a partial ρ near 0 (large p) means the dose effect on final pass@1 is carried by where each model starts (mediated); a partial ρ that stays positive and small-p would mean dose matters beyond the head start.

## W7 — Track S at SmolLM2's batch

Source: `results/phase15/w7/w7_table.json` (`python -m analysis.phase15.w7`). Exploratory after A20.

### Pre-RL (frozen main Track S config: add 3, sub 2, sort 7; 64 samples)

| arm | pass@1 | pass@8 | pass@64 |
| --- | --- | --- | --- |
| A_S | 0.068 | 0.353 | 0.785 |
| B_S | 0.853 | 0.975 | 0.992 |
| C_S | 0.849 | 0.962 | 0.982 |
| D_S | 0.768 | 0.945 | 0.975 |

### RL (A_S 3e-5, B_S 1e-5, C_S 3e-5, D_S 3e-5; cap 1,500)

RL runs not all in yet.

### SFT (R8 on B_S; A_S at the pick; 300 steps)

| run | pass@1 0 → 300 | Δ val_mix | Δ val_fwe (FineWeb-Edu shard) | KL |
| --- | --- | --- | --- | --- |
| p15-w7-s-A-lr3e-5 | 0.067 → 0.875 | +0.0049 | +0.0029 | 0.0470 |
| p15-w7-s-B-lr1e-4 | 0.856 → 0.969 | +0.0039 | +0.0029 | 0.0033 |
| p15-w7-s-B-lr1e-5 | 0.856 → 0.976 | +0.0004 | +0.0003 | 0.0026 |
| p15-w7-s-B-lr3e-5 | 0.856 → 0.977 | +0.0011 | +0.0008 | 0.0034 |

## Open decisions for the human (STATUS)

(made provisionally overnight; reversible)

1. **W7 task set (A20).** R4's harder Track S set failed its B_S pass@1 ≤ 0.70 check on every R4 choice, so per the X1
   precedent it was stopped; W7 runs on the **main Track S config**. RL seeds 1–2: **restored by your answer (A24)**.
   Still open: the main-config choice itself (the alternative is no W7 RL, "not run (R4)", as W4).

## Amendments (configs/phase15/PREREG.md)

| # | dated | first sentence |
| --- | --- | --- |
| A1 | 2026-12-29 00:35 IST, before any W3c step; decided by the hu | The prompt's R1 extends each run from |
| A2 | 2026-12-29 00:35 IST | The human (2026-12-29, ≈ 00:25): "do runs in parallel using full azure capacity". |
| A4 | 2026-12-29 00:50 IST, committed `48132dd`; the human's decis | 1. |
| A5 | 2026-12-29 01:20 IST, before any W2, W4-RL, W6 or W7 step; d | 1. |
| A6 | 2026-12-29 01:30 IST; the human: "there is no issue of cost, | 1. |
| A7 | 2026-12-29 01:42 IST; human: "too much time ... use free ava | The 300-step side runs move to one Kaggle account (`vivekgupta008`, 2 kernels × 2 T4, |
| A8 | 2026-12-29 01:43 IST; human: "also can use runpod with the b | W6 seed 3's |
| A10 | 2026-12-29 01:56 IST; human: run the queued Kaggle T4 runs o | RunPod had no T4-class GPU in stock (every A4000–4090/L4/L40 unavailable; only A100/H100 at ≥ $2.09/h, |
| A11 | 2026-12-29 01:58 IST; human: "use colab t4" | Two Colab T4 lanes (the human's own account and Abhinav |
| A12 | 2026-12-29 02:05 IST | W5's six k = 4 runs (`configs/phase15/jobs/40_w5.json`) first go to a Colab T4 lane |
| A13 | 2026-12-29 02:06 IST; dependency audit, no new data seen | 1. |
| A14 | 2026-12-29 02:41 IST; free Azure ML low-priority quota, 24 v | Six lanes on an Azure ML |
| A15 | 2026-12-29 04:49 IST; the human: "use all available GPUs pro | W2's 36 SFT runs |
| A16 | 2026-12-29 06:11 IST; scheduling only, no analysis change | (1) W7: the converted SmolLM2 checkpoint at step 0 |
| A17 | 2026-12-29 06:17 IST; data seen: W4's R4 calibration of seed | R4 discards all five kinds (A's pass@64 ≤ 0.06 at every size; pass@1 ≤ |
| A18 | 2026-12-29 08:51 IST; data seen: W2's 36 runs and G3; W1's R | G3 fails (logged 08:47); the Decision's NO-GO for scaling stands and nothing below can change it. |
| A19 | 2026-12-29 11:58 IST; engineering fault, no analysis change | W6 seed 4's stable run was stopped by stability |
| A20 | 2026-12-29 12:19 IST; data seen: W7's R4 calibration of A_S, | R4 picks add 1, sub 1, sort 2, all with B_S pass@1 > 0.70: A3.16's check fails; as in X1, the harder |
| A21 | 2026-12-29 15:04 IST; data seen: none, an operations inciden | After the A100's |
| A22 | 2026-12-29 15:10 IST; data seen: none from W7 SFT; W7 RL A_S | W7's SFT forgetting sets. |
| A23 | 2026-12-29 18:22 IST; scheduling and W7 step 2 only; no rule | (1) W6 seed 4's RL notebook |
| A24 | 2026-12-29 18:51 IST; the human, answering A20's open questi | W7's RL-seed replicates are restored as the prompt designed them: RL seeds 1 and 2 for A_S (3e-5) and B_S (1e-5), on |
| A25 | 2026-12-29 20:23 IST; scheduling only, no rule or analysis c | (1) W1's three A100 parts were unbalanced: |
| A26 | 2026-12-29 23:06 IST; scheduling only; the human: "use all a | (1) W6 seed 5's pre-RL measurements move from Azure ML lane aml35 (still queued, about 5 T4-hours as one lane) to the |
