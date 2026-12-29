# Dose mediation on Phase 1's seed-level points (6 doses × 3 seeds)

Partial Spearman of final pass@1 (step 300) with the cooldown fraction, given pre-RL pass@1 (step 0) or pre-RL pass@64. Source: `results/phase15/mediation/mediation.json` (`python -m analysis.phase15.mediation`).

| RL LR | n | ρ(dose, final) | partial ρ given pass@1 | partial ρ given pass@64 |
| --- | --- | --- | --- | --- |
| 3e-05 | 18 | +0.42 (p = 0.09) | -0.51 (p = 0.04) | -0.14 (p = 0.60) |
| 1e-05 | 18 | +0.83 (p = 0.00) | -0.05 (p = 0.85) | +0.59 (p = 0.01) |

Reading: a partial ρ near 0 (large p) means the dose effect on final pass@1 is carried by where each model starts (mediated); a partial ρ that stays positive and small-p would mean dose matters beyond the head start.
