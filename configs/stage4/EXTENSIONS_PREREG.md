# Stage 4 extensions and analysis additions (pre-registered)

**Written 2026-12-27 16:45 IST, before any step-300 eval of the wave-1 RL-LR sweep was opened.**

What I had seen of wave 1 when I wrote this:
- **Part a** (`gvivek008/cooldown-phase1-s4-sweep-w1a`): only `rl/pair_job.py`'s job lines in the Kaggle log. These were the start command of each run and, for seed-0 A and B at LR 1e-5, `status ok, returncode 0, finished true, minutes 77.4` (and `pruned_mb`).
  - No eval line, `eval.jsonl` or `steps.jsonl` of any sweep run was printed or downloaded.
  - **No step-300 (or any post-pilot) pass@1 has been seen.**
- **Part b**: only its Kaggle status, `RUNNING`.
- **Already disclosed in `RL_LR_PREREG.md`**: the pilot's step-0 and step-25 evals of seed-0 A and B at 1e-5.
- **Pre-RL numbers, which this file uses by design:**
  - The Stage 3 calibration CSVs.
  - The Colab pass@k of 12 models (`results/stage3/passk-colab/`).
  - The Stage 3 measurements.

X1 is therefore **not** labelled "written after seeing seed-0 A/B at 1e-5".

This file changes no hypothesis, arm, seed count, recipe setting or decision rule in `EXPERIMENT_SPEC.md` or `RL_LR_PREREG.md`. H2 is still read on the pre-registered tasks (`configs/stage4/task_config_track_n.json`). Everything here is an extension or an extra report.

## X1 — matched-headroom comparison

**Why.** The frozen tasks (mul 3 + sort 8) were calibrated on seed-0 A.
- Before RL, B sits near the ceiling on them: Colab pass@k, seed 0, mul 3 pass@1 0.651, pass@8 0.951, pass@64 1.000.
- Most of B's GRPO groups are therefore all-correct and carry no advantage.
- So a small Δ for B may be the ceiling, not sharpness. X1 gives B headroom.

**Cell choice.** The cells come from the existing seed-0 B sweep, `results/stage3/calib-n-s0/B/calibration.csv` (val split, 16 problems × 32 samples per cell). No new compute is used to choose them.
- **Rule:** the same as the A calibration. Per kind, pass@1 must be in [0.10, 0.40] and pass@32 in [0.60, 0.90]; choose the size nearest pass@1 0.25, then the smaller size.
- **Extra constraint:** on the chosen cell, seed-0 A's pass@8 ≥ 0.20, from `results/stage3/calib-n-s0/A/calibration.csv`.
- **Kinds:** mul and sort only, the kinds of the frozen config, so X1 changes only the size. On add, sub, max, min and count, B's pass@1 is ≥ 0.91 at every size, so no cell is anywhere near the band.

**Result of the rule: no cell meets both constraints.**
- **mul 5** is B's only in-band cell (B pass@1 0.176, pass@32 0.875), but A's pass@8 there is 0.043 < 0.20.
- **sort:** no size is in B's band.

So, as the task prompt directs, I choose per kind the cell **closest to both constraints**.
- **Distance:** the sum of how far each of the three numbers lies outside its allowed range: B pass@1 vs [0.10, 0.40], B pass@32 vs [0.60, 0.90], A pass@8 vs [0.20, 1].
- **Ties:** the smaller size wins.

| kind | size | B pass@1 | B pass@8 | B pass@32 | A pass@1 | A pass@8 | A pass@32 | distance |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| mul | 3 | 0.596 | 0.937 | 1.000 | 0.230 | 0.605 | 0.812 | 0.296 |
| mul | 4 | 0.475 | 0.980 | 1.000 | 0.141 | 0.504 | 0.750 | 0.175 |
| **mul** | **5** | 0.176 | 0.629 | 0.875 | 0.006 | 0.043 | 0.125 | **0.157** |
| sort | 6 | 0.846 | 0.964 | 1.000 | 0.346 | 0.759 | 0.875 | 0.546 |
| sort | 7 | 0.674 | 0.931 | 0.938 | 0.215 | 0.671 | 0.812 | 0.312 |
| sort | 8 | 0.783 | 0.982 | 1.000 | 0.256 | 0.611 | 0.688 | 0.483 |
| sort | 9 | 0.627 | 0.944 | 1.000 | 0.066 | 0.372 | 0.750 | 0.327 |
| **sort** | **10** | 0.609 | 0.921 | 0.938 | 0.088 | 0.389 | 0.688 | **0.247** |

Larger sizes lie outside the pretraining sizes (`tasks/gen.py` PRETRAIN_SIZES) and were not calibrated.

**The X1 task config is mul 5 + sort 10** (`configs/stage4/task_config_x1.json`).

Two caveats are written down now:
1. **A barely solves mul 5.** Its pass@8 is 0.043, so A has little learning signal on that half.
2. **sort 10 runs close to the length limit.** At 256 new tokens, 43% of B's and 27% of A's sort-10 samples hit the maximum length. The cap is the recipe's and is not changed, so part of sort 10's difficulty is length.

**Verification before any X1 run.** On Colab: pass@k of seed-0 A and B on the two chosen cells (test split, 256 problems × 64 samples, T = 1).
- This only reports how far the 16-problem CSV numbers move.
- It does not re-choose the cells, unless B's pass@1 on a chosen cell comes out above 0.70. In that case the cell gives no headroom, I stop and report to the human before running X1.

**Runs:** A, B, C × seeds 0–2.
- **LR:** each arm runs at its wave-1 pick (`RL_LR_PREREG.md`); C uses B's pick.
- **Recipe and eval:** exactly the Stage 4 recipe: 300 steps, eval every 25 steps on 512 held-out problems of the X1 config.
- **Total:** 9 runs.

**Predictions, written before any X1 result:**
- **Under H1** (cooldown sharpness hurts RL): A's advantage in Δ and in final pass@1 over B persists when B has headroom.
- **Under the ceiling explanation:** it vanishes; B's Δ ≥ A's Δ on the X1 tasks.
- **Reading:** per seed, paired. "Persists" means mean over seeds of (Δ_A − Δ_B) > 0 with all three seeds the same sign. "Vanishes" means mean ≤ 0. Anything else is reported as mixed.
- X1 does not replace H2. Every mention of X1 says it is an extension.

## Analysis additions (CPU, free)

1. **Paired by seed.** Every Stage 4 comparison of two arms reports the three per-seed paired differences (for example B_s − A_s for s = 0, 1, 2) and their mean ± std, not only arm means.
   - Why: before RL, seed-1 A's mul-3 pass@1 is 0.121 against seed-0 A's 0.261, while B is 0.660 vs 0.651.
2. **Headroom-normalised gain** (p₁ − p₀) / (1 − p₀), where p₀ is pass@1 at step 0 and p₁ at step 300, at T = 1 on the eval set.
   - Reported next to Δ = p₁ − p₀, labelled **not pre-registered in the spec**.
3. **Mixed-group fraction.**
   - **Definition:** per step, the fraction of the 64 prompts whose 8 rewards are not all equal. These are exactly the prompts with a non-zero advantage under the group-mean baseline, i.e. the only prompts that produce a gradient.
   - **Source:** 1 − `zero_adv_group_frac` in `steps.jsonl`, which every run already logs, past and future.
   - Because the format reward (0.1) differs from the correct reward (1.0), a group can be mixed without being mixed in correctness. So future runs also log `correct_mixed_group_frac` (8 samples neither all-correct nor all-incorrect). Past runs have only the first definition.
   - Added to `rl/metrics.py` with a test, and plotted against step for A vs B.
   - **Prediction under H1's alternative (the ceiling):** B's fraction is much lower than A's from step 0.
4. **Repetition after the marker (Q2b).**
   - **Definition:** the fraction of completions where some token 4-gram repeats ≥ 3 times in the text after the last `####`.
   - **Past runs:** computed post hoc from `rollouts.jsonl` (4 logged completions per step, so ≈ 1,200 per run).
   - **Future runs:** also logged per step on all rollouts.
   - Reported beside the pre-registered whole-completion rate, which stays as defined.
5. **pass@8 and greedy pass@1** beside pass@1 at every eval (already in `eval.jsonl`).
   - Also pass@64 before (Colab pass@k job) and after RL on the same 512 problems.
   - **Reading:** a rise in pass@1 with flat pass@64 is sharpening of the distribution, not new problems solved.
