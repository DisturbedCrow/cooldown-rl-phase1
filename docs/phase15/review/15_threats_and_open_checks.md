# 15. Where the conclusion could be wrong, and checks not yet run

*Written for the reviewer. It states no new number: the figures quoted are from analysis/phase15/ROBUST.md (robust.json). Each item says what would change the reading and whether the data to check it already exists.*

## A. The verdict itself

1. **The NO-GO is mechanical.** The Decision says NO-GO if G3 fails; G3 failed. G3's statistic (B − C at matched accuracy, must exceed 2 × paired sd) reads B early in its run (page 6, figure 4). The pre-registered gate may simply have been the wrong test for the question; deciding whether Phase 2 should run anyway is a judgment, not a rule.
2. **The 2-sd bar is an effect-size bar (d > 2), not a significance test.** Several matched-move results pass a t-test but not the 2-sd rule (e.g. A33.2: +0.0123 ± 0.0113 (n 6, 5/6 > 0, one-sided p 0.023; 95% CI [+0.0004, +0.0242])).

## B. Is "B forgets more per unit move" real?

3. **‖Δθ‖ is not a parameterization-free measure of a move.** B (after the LR decay) sits at a lower-loss point than C; equal L2 distance may mean a larger change in function where curvature is higher. Matching on KL to the base model, on in-distribution gain, or on a Fisher-weighted norm could give a different answer. *Data to check: SFT `eval.jsonl` has `kl_exact` every 25 steps; RL `steps.jsonl` has `kl`. Not computed.*
4. **Linear interpolation.** SFT reads are between 25-step eval points (fine grid). RL's A33.2 interpolates C between its 3e-5 and 1e-4 finals (‖Δθ‖ ≈ 4 → 11): forgetting is convex in the move (page 7, figure 6), so the chord overestimates C at B's norm, which biases B − C downward (conservative). A33.1's beside-statistic extrapolates on 5 of 6 seeds; its primary statistic is a direct match (+0.0005 ± 0.0003 (n 6, 6/6 > 0, one-sided p 0.002; 95% CI [+0.0003, +0.0008])).
5. **Absolute size.** The matched-move means are 0.0005–0.0176 nats, against a gap in absolute held-out loss before fine-tuning of 0.159–0.168 nats in B's favour (C − B `val_fwe` at step 0, six seeds; page 6, figure 15). Whether the effect matters depends on the use; `val_fwe` is the only forgetting measure (no downstream benchmarks).
6. **Forking paths.** A28–A33 were added after G3 (each says what had been seen). A29 was written before seeds 3–5's data, A32 and A33 before their own runs, but the choice of which follow-ups to run was made after seeing earlier ones. Only the SFT matched-norm family is Holm-corrected.
7. **One model size and one task family.** Track N is 81M parameters trained on 1B tokens, with synthetic arithmetic and sorting tasks. Track S (SmolLM2-135M) has one pretraining seed; its three points per LR are SFT data-order seeds, i.e. within-model noise only (page 10).
8. **RL at 1e-4 is unstable for some runs.** At RL LR 1e-4 seed 1's C gained no RL accuracy (A18's flag); A33.2 is reported with and without it.

## C. Is "no plasticity benefit from skipping the cooldown" right?

9. **Ceiling.** The arms converge to similar pass@1 near the 1,500-step cap (page 8, figure 8); the tasks may be too easy to separate plasticity from starting point. R4 found no usable out-of-distribution task at 81M, so G5 (OOD) is not evaluable.
10. **Equivalence margin.** R5's margin is ±0.02 pass@1; check how close each 90% CI bound is to it (page 8, figure 10), and that D − B is read at step 300, not at saturation.
11. **Dose mediation.** Pre-RL pass@64 is at its ceiling for doses ≥ 5%; the six doses within a seed are not independent. The seed-stratified test leaves a small residual dose effect at RL LR 1e-5 (page 8).
12. **LR picks differ by arm.** B's RL LR pick is 1e-5, A's and C's 3e-5 (R3). Comparisons at each arm's pick mix LR with arm; W5 (off-policy) has the same issue except in A31's matched-LR re-run (page 9).

## D. Engineering

13. **Mixed hardware.** Runs used Azure T4/A100, Azure ML T4, Kaggle and Colab. G6 measured the hardware effect for RL; one Track S SFT run is identical to 5 decimals on A100 and T4 (page 11).
14. **300-step forgetting vs 1,500-step accuracy.** Forgetting is measured on 300-step finals; plasticity on runs to 1,500 steps. A reviewer may want forgetting at the saturation step too: 22 of the 23 runs that reached step 1,500 have that checkpoint on the Hub (not: `rl-p15-w3c-n-s2-C-lr3e-5`; HUB.md lists the steps kept per run).

## E. Checks a reviewer may want next (data or checkpoints exist; not run)

- B − C at matched KL (SFT from `eval.jsonl`, RL from `steps.jsonl`) — item 3.
- B − C forgetting on downstream tasks or other held-out sets, from the step-300 checkpoints on the Hub — item 5.
- More Track S pretraining seeds, or a larger model (Phase 2's pilot at 360M re-tests G3; page 16) — item 7.
- Forgetting of the 1,500-step RL finals (W3c, W6) — item 14.
- A harder or OOD task set where the arms do not saturate — item 9.
