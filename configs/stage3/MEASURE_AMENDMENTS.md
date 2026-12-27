# Stage 3 measurement amendments

The rule in `EXPERIMENT_SPEC.md` §8 stands as written. Each amendment below is dated, adds to the rule, and never removes a pre-registered quantity.

## Amendment 1 — solution density: wider σ and the task condition (2026-12-27 16:35 IST, human decision D1(a))

**What was seen first.** At the pre-registered σ ∈ {1e-3, 3e-3, 1e-2} with 20 draws, the loss-only density was 1.00 for every arm, σ and seed measured. The largest loss increase was 0.0018 nats (seed 0, B, σ 1e-2), against a threshold of 0.105 (`results/stage3/measure-n-s*/measure.json`). So the measure cannot separate the arms at those scales. This amendment is written after seeing that, and says so.

**Changes:**
1. **The task condition is implemented.** The spec defines density as the fraction of draws that retain ≥ 90% of task pass@1 **and** ≥ 90% of val-loss quality. The code computed only the loss condition until now (`analysis/measure/density.py` said so).
   - **Task pass@1:** greedy decoding of 64 held-out test-split problems of the frozen Stage 4 task config (mul 3 + sort 8; `rl.problems.eval_problems`, seed 0), scored by the hardened verifier (`analysis/measure/taskacc.py`).
   - **A draw passes the task condition** when pass@1(θ + σ d) ≥ 0.9 × pass@1(θ).
   - **Greedy decoding uses no randomness**, so adding it changes no direction and no loss delta (tested).
   - **New fields per σ:** `density_task`, `density_both` and the per-draw `pass1s`. **`density_both` is the spec's density.**
   - **`density` keeps its loss-only meaning**, so earlier files stay comparable.
2. **Wider σ ∈ {0.03, 0.1, 0.3}**, 10 draws each, both conditions. Measured on A, B, C and D × seeds 0–2 (pod M, `train/measure_pod.py`).
3. **Still reported:** the pre-registered σ with 20 draws, now with both conditions.
   - A, B and C were measured loss-only before, so pod M re-runs their density with both conditions.
   - Every other model gets both conditions in its first measurement.

**How it is read.**
- **H3** (mechanism) uses density at the pre-registered σ, as pre-registered.
- **If that density is 1.0 for every model**, it carries no rank information. The H3 scatter then reports Spearman ρ only for trace, λ_max and entropy, and shows the wider-σ density as **exploratory**.
- **No σ is chosen after looking at which one separates the arms best.** All three wider σ are reported together.

## Amendment 2 — interpolation (Q3, 2026-12-27 16:35 IST)

The spec's interpolation (A→B, C→B loss paths) was never measured: the launch pods' 3-minute cap was hit before it.
- **Pod M runs it:** per seed, 11 points, on the same val_mix tokens (8 × 16 × 1024, val seed 4242), with the pods' code (`analysis/measure/interpolation.py`).
- **Not a rule change:** it is the pre-registered measurement, finally run.

## Note — micro-batch on Colab

Colab measurements use `--micro_batch 2`, because a T4 has 15 GB. Pods use 4. The micro-batch only splits each fixed batch for memory; the exactness test (`tests/test_measure.py::test_lm_hvp_is_exact_and_micro_batching_changes_nothing`) shows the HVP is unchanged.

Pod M re-measures seed-1 C, which Colab measured, and compares the two before any Colab measurement is used (`n-s1-C-recheck`). The comparison is reported whether it passes or not.
