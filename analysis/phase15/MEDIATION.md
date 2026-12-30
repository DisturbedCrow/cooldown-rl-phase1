# Dose mediation on Phase 1's seed-level points (6 doses × 3 seeds)

Partial Spearman of final pass@1 (step 300) with the cooldown fraction, given pre-RL pass@1 (step 0) or pre-RL pass@64. Source: `results/phase15/mediation/mediation.json` (`python -m analysis.phase15.mediation`).

| RL LR | n | ρ(dose, final) | partial ρ given pass@1 | partial ρ given pass@64 |
| --- | --- | --- | --- | --- |
| 3e-05 | 18 | +0.42 (p = 0.09) | -0.51 (p = 0.04) | -0.14 (p = 0.60) |
| 1e-05 | 18 | +0.83 (p = 0.00) | -0.05 (p = 0.85) | +0.59 (p = 0.01) |

## With W6's seeds 3–5 (A27: 6 doses × 6 seeds)

Incomplete: the runs are still landing; this table is not the result until all 36 points per LR are in. Seeds 3–5: W6's RL runs on Azure T4s (`results/phase15/w6/`), pre-RL pass@64 from the same calibration script. Source: `results/phase15/mediation/mediation36.json`.

| RL LR | n | ρ(dose, final) | partial ρ given pass@1 | partial ρ given pass@64 |
| --- | --- | --- | --- | --- |
| 3e-05 | 31 | +0.39 (p = 0.03) | -0.61 (p = 0.00) | — |
| 1e-05 | 30 | +0.77 (p = 0.00) | +0.01 (p = 0.95) | — |

## Seed-stratified (A29.4: seed fixed effects, dose permuted within seed, 10,000 draws)

| points | RL LR | n | ρ(dose, final − seed mean) | p | ρ(dose, residual given pre-RL pass@1) | p |
| --- | --- | --- | --- | --- | --- | --- |
| Phase 1 (seeds 0–2) | 3e-05 | 18 | +0.70 | 0.0038 | +0.05 | 0.8538 |
| Phase 1 (seeds 0–2) | 1e-05 | 18 | +0.95 | 0.0001 | +0.40 | 0.1283 |
| with seeds 3–5 (incomplete) | 3e-05 | 31 | +0.71 | 0.0001 | +0.06 | 0.7766 |
| with seeds 3–5 (incomplete) | 1e-05 | 30 | +0.96 | 0.0001 | +0.33 | 0.1200 |

Pre-RL pass@64 is ≥ 0.98 for every dose ≥ 5% (a ceiling), so the 'given pass@64' columns cannot absorb a dose effect; the stratified residual test (given pass@1) is the one to read (A29.4).

Reading: a partial ρ near 0 (large p) means the dose effect on final pass@1 is carried by where each model starts (mediated); a partial ρ that stays positive and small-p would mean dose matters beyond the head start.
The 36 points are 6 per seed, so they are not independent draws: the p-values treat them as if they were (as the 18-point ones do).
