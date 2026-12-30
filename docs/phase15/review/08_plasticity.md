# 8. Plasticity: saturation, equivalence and dose mediation (G4, R5, W6, A27)

![RL to saturation: pass@1 against RL step](https://raw.githubusercontent.com/DisturbedCrow/cooldown-rl-phase1/master/analysis/phase15/fig/review/08_rl_learning_curves.png)

*The arms converge to similar pass@1 by the 1,500 cap (G4: PASS). B starts highest; the plasticity question is whether A or C catch up faster.* Data: `results/phase15/w3c/*/eval.jsonl`, `results/phase15/w6/*/eval.jsonl`. Script: [`analysis/phase15/review_figs.py`](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/phase15/review_figs.py).

## W6 — equivalence on six pretraining seeds (R5)

*From [docs/PHASE15.md](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/docs/PHASE15.md), section “W6 — equivalence on six pretraining seeds (R5)”.*


C − B at Set 1's saturation step (1500); D − B at step 300 (A6.1). Source: `results/phase15/r5/r5_table.json` (`python -m analysis.phase15.r5`).

Seeds 0–2 pair W3c's B (Azure T4) with Phase 1's D (wave 2) for D − B: two platforms, whose hardware difference G6 measured at ≤ 0.003. R7 passed, so the CIs are the paired ones.

| contrast | step | n | per-seed differences | mean | sd | 90% CI | outcome |
| --- | --- | --- | --- | --- | --- | --- | --- |
| C-B | 1500 | 6 | s0 -0.006, s1 +0.012, s2 +0.012, s3 +0.026, s4 +0.009, s5 -0.004 | +0.0083 | 0.0119 | [-0.0014, +0.0181] | equivalent |
| D-B | 300 | 6 | s0 -0.016, s1 -0.001, s2 +0.013, s3 -0.004, s4 -0.002, s5 -0.016 | -0.0044 | 0.0110 | [-0.0134, +0.0047] | equivalent |

### The six-seed table

pass@1 on the 512 held-out problems (8 samples each); pre-RL pass@64 from `results/stage3/passk-colab` (512 problems × 64 samples). Seeds 0–2: W3c (B, C) and Phase 1 wave 2 (D); seeds 3–5: W6.

| seed | pre-RL pass@64 B | C | D | B at 300 | D at 300 | B at 1500 | C at 1500 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 0.992 | 0.893 | 0.979 | 0.851 | 0.835 | 0.913 | 0.907 |
| 1 | 0.998 | 0.932 | 0.994 | 0.855 | 0.854 | 0.929 | 0.941 |
| 2 | 0.988 | 0.844 | 0.977 | 0.823 | 0.837 | 0.904 | 0.916 |
| 3 | 0.992 | 0.900 | 0.980 | 0.802 | 0.798 | 0.894 | 0.920 |
| 4 | 0.990 | 0.846 | 0.986 | 0.798 | 0.796 | 0.894 | 0.903 |
| 5 | 0.840 | 0.814 | 0.828 | 0.824 | 0.808 | 0.900 | 0.896 |

![R5: final pass@1 of C and D against B, six seeds](https://raw.githubusercontent.com/DisturbedCrow/cooldown-rl-phase1/master/analysis/phase15/fig/review/10_r5_equivalence.png)

*Equivalent when the 90% CI lies inside the margin (TOST at 5%). C − B is read at the 1,500 cap, D − B at step 300.* Data: `results/phase15/r5/r5_table.json`. Script: [`analysis/phase15/review_figs.py`](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/phase15/review_figs.py).

*Included unchanged from [analysis/phase15/R5.md](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/phase15/R5.md) (generated; do not edit here).*


C − B at Set 1's saturation step (1500); D − B at step 300 (A6.1). Source: `results/phase15/r5/r5_table.json` (`python -m analysis.phase15.r5`).

Seeds 0–2 pair W3c's B (Azure T4) with Phase 1's D (wave 2) for D − B: two platforms, whose hardware difference G6 measured at ≤ 0.003. R7 passed, so the CIs are the paired ones.

| contrast | step | n | per-seed differences | mean | sd | 90% CI | outcome |
| --- | --- | --- | --- | --- | --- | --- | --- |
| C-B | 1500 | 6 | s0 -0.006, s1 +0.012, s2 +0.012, s3 +0.026, s4 +0.009, s5 -0.004 | +0.0083 | 0.0119 | [-0.0014, +0.0181] | equivalent |
| D-B | 300 | 6 | s0 -0.016, s1 -0.001, s2 +0.013, s3 -0.004, s4 -0.002, s5 -0.016 | -0.0044 | 0.0110 | [-0.0134, +0.0047] | equivalent |

## The six-seed table

pass@1 on the 512 held-out problems (8 samples each); pre-RL pass@64 from `results/stage3/passk-colab` (512 problems × 64 samples). Seeds 0–2: W3c (B, C) and Phase 1 wave 2 (D); seeds 3–5: W6.

| seed | pre-RL pass@64 B | C | D | B at 300 | D at 300 | B at 1500 | C at 1500 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 0.992 | 0.893 | 0.979 | 0.851 | 0.835 | 0.913 | 0.907 |
| 1 | 0.998 | 0.932 | 0.994 | 0.855 | 0.854 | 0.929 | 0.941 |
| 2 | 0.988 | 0.844 | 0.977 | 0.823 | 0.837 | 0.904 | 0.916 |
| 3 | 0.992 | 0.900 | 0.980 | 0.802 | 0.798 | 0.894 | 0.920 |
| 4 | 0.990 | 0.846 | 0.986 | 0.798 | 0.796 | 0.894 | 0.903 |
| 5 | 0.840 | 0.814 | 0.828 | 0.824 | 0.808 | 0.900 | 0.896 |

## Dose mediation

*From [docs/PHASE15.md](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/docs/PHASE15.md), section “Dose mediation”.*


Partial Spearman of final pass@1 (step 300) with the cooldown fraction, given pre-RL pass@1 (step 0) or pre-RL pass@64. Source: `results/phase15/mediation/mediation.json` (`python -m analysis.phase15.mediation`).

| RL LR | n | ρ(dose, final) | partial ρ given pass@1 | partial ρ given pass@64 |
| --- | --- | --- | --- | --- |
| 3e-05 | 18 | +0.42 (p = 0.09) | -0.51 (p = 0.04) | -0.14 (p = 0.60) |
| 1e-05 | 18 | +0.83 (p = 0.00) | -0.05 (p = 0.85) | +0.59 (p = 0.01) |

### With W6's seeds 3–5 (A27: 6 doses × 6 seeds)

All 36 points per LR are in. Seeds 3–5: W6's RL runs on Azure T4s (`results/phase15/w6/`), pre-RL pass@64 from the same calibration script. Source: `results/phase15/mediation/mediation36.json`.

| RL LR | n | ρ(dose, final) | partial ρ given pass@1 | partial ρ given pass@64 |
| --- | --- | --- | --- | --- |
| 3e-05 | 36 | +0.31 (p = 0.06) | -0.58 (p = 0.00) | -0.06 (p = 0.72) |
| 1e-05 | 36 | +0.72 (p = 0.00) | +0.14 (p = 0.42) | +0.57 (p = 0.00) |

### Seed-stratified (A29.4: seed fixed effects, dose permuted within seed, 10,000 draws)

| points | RL LR | n | ρ(dose, final − seed mean) | p | ρ(dose, residual given pre-RL pass@1) | p |
| --- | --- | --- | --- | --- | --- | --- |
| Phase 1 (seeds 0–2) | 3e-05 | 18 | +0.70 | 0.0038 | +0.05 | 0.8538 |
| Phase 1 (seeds 0–2) | 1e-05 | 18 | +0.95 | 0.0001 | +0.40 | 0.1283 |
| with seeds 3–5 | 3e-05 | 36 | +0.72 | 0.0001 | +0.05 | 0.7790 |
| with seeds 3–5 | 1e-05 | 36 | +0.96 | 0.0001 | +0.38 | 0.0364 |

Pre-RL pass@64 is ≥ 0.98 for every dose ≥ 5% (a ceiling), so the 'given pass@64' columns cannot absorb a dose effect; the stratified residual test (given pass@1) is the one to read (A29.4).

Reading: a partial ρ near 0 (large p) means the dose effect on final pass@1 is carried by where each model starts (mediated); a partial ρ that stays positive and small-p would mean dose matters beyond the head start. The 36 points are 6 per seed, so they are not independent draws: the p-values treat them as if they were (as the 18-point ones do).

![Dose mediation: does more cooldown help RL beyond where the model starts?](https://raw.githubusercontent.com/DisturbedCrow/cooldown-rl-phase1/master/analysis/phase15/fig/review/11_dose_mediation.png)

*Left: final pass@1 rises with the cooldown fraction. Right: the same points against pre-RL pass@1; the seed-stratified test (A29.4) asks whether dose still predicts the final once pre-RL pass@1 is accounted for.* Data: `results/phase15/mediation/mediation36.json`. Script: [`analysis/phase15/review_figs.py`](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/phase15/review_figs.py).

*Included unchanged from [analysis/phase15/MEDIATION.md](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/phase15/MEDIATION.md) (generated; do not edit here).*


Partial Spearman of final pass@1 (step 300) with the cooldown fraction, given pre-RL pass@1 (step 0) or pre-RL pass@64. Source: `results/phase15/mediation/mediation.json` (`python -m analysis.phase15.mediation`).

| RL LR | n | ρ(dose, final) | partial ρ given pass@1 | partial ρ given pass@64 |
| --- | --- | --- | --- | --- |
| 3e-05 | 18 | +0.42 (p = 0.09) | -0.51 (p = 0.04) | -0.14 (p = 0.60) |
| 1e-05 | 18 | +0.83 (p = 0.00) | -0.05 (p = 0.85) | +0.59 (p = 0.01) |

## With W6's seeds 3–5 (A27: 6 doses × 6 seeds)

All 36 points per LR are in. Seeds 3–5: W6's RL runs on Azure T4s (`results/phase15/w6/`), pre-RL pass@64 from the same calibration script. Source: `results/phase15/mediation/mediation36.json`.

| RL LR | n | ρ(dose, final) | partial ρ given pass@1 | partial ρ given pass@64 |
| --- | --- | --- | --- | --- |
| 3e-05 | 36 | +0.31 (p = 0.06) | -0.58 (p = 0.00) | -0.06 (p = 0.72) |
| 1e-05 | 36 | +0.72 (p = 0.00) | +0.14 (p = 0.42) | +0.57 (p = 0.00) |

## Seed-stratified (A29.4: seed fixed effects, dose permuted within seed, 10,000 draws)

| points | RL LR | n | ρ(dose, final − seed mean) | p | ρ(dose, residual given pre-RL pass@1) | p |
| --- | --- | --- | --- | --- | --- | --- |
| Phase 1 (seeds 0–2) | 3e-05 | 18 | +0.70 | 0.0038 | +0.05 | 0.8538 |
| Phase 1 (seeds 0–2) | 1e-05 | 18 | +0.95 | 0.0001 | +0.40 | 0.1283 |
| with seeds 3–5 | 3e-05 | 36 | +0.72 | 0.0001 | +0.05 | 0.7790 |
| with seeds 3–5 | 1e-05 | 36 | +0.96 | 0.0001 | +0.38 | 0.0364 |

Pre-RL pass@64 is ≥ 0.98 for every dose ≥ 5% (a ceiling), so the 'given pass@64' columns cannot absorb a dose effect; the stratified residual test (given pass@1) is the one to read (A29.4).

Reading: a partial ρ near 0 (large p) means the dose effect on final pass@1 is carried by where each model starts (mediated); a partial ρ that stays positive and small-p would mean dose matters beyond the head start. The 36 points are 6 per seed, so they are not independent draws: the p-values treat them as if they were (as the 18-point ones do).

*Included unchanged from [analysis/phase15/W3C.md](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/phase15/W3C.md) (generated; do not edit here).*


Saturation step `S*` = 1500 (R1 stop).

| arm | pre-RL pass@64 | pass@1 at `S*` (mean ± sd) | residual | band (1.5 sd) | within |
|---|---|---|---|---|---|
| A | 0.824 | 0.898 ± 0.016 | -0.0096 | 0.0236 | True |
| B | 0.993 | 0.915 ± 0.013 | -0.0053 | 0.0192 | True |
| C | 0.889 | 0.921 ± 0.018 | +0.0113 | 0.0269 | True |

Fit: logit(y) = 2.211 + 0.048 · logit(p̃). B − A +0.017, C − A +0.023, B − C -0.006 at `S*`.

R2: 45 run-boundary checks, 0 collapsed.

**G4 PASS: final pass@1 explained by pre-RL pass@64 for every arm (head-start reading stands)**
