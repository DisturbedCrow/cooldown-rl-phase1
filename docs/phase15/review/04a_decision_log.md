# 4a. Decision log (2026-12-29): every rule application, verbatim

*Each entry of [results/phase15/decisions.jsonl](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/results/phase15/decisions.jsonl) (written by the script that applied the rule), in order; floats rounded to 5 significant digits here, full precision in the file. Entries 1–23 of 36.*

## Latest application of each rule (docs/PHASE15.md)

*From [docs/PHASE15.md](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/docs/PHASE15.md), section “Other decision rules (latest application of each)”.*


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
| W5 (A5.5) | 2026-12-30 00:53 | prediction does not hold (fails on seed(s) 0, 1, 2) |
| R5 (C-B) | 2026-12-30 02:08 | equivalent |
| R5 (D-B) | 2026-12-30 02:08 | equivalent |
| A30 same-direction probe (exploratory) | 2026-12-30 16:01 | mixed (A30's reading, 6 seeds): R = ΔL(B + t·dC) / ΔL(C + t·dB) at t = 1: 1.28, 1.19, 1.93, 2.14, 1.61, 2.80; t = 2: 1.30, 1.38, 1.82, 1.77, 1.51, 2.24; random  |
| A28/A29 robustness of the forgetting claims (exploratory) | 2026-12-30 18:41 | SFT 3e-5: B forgets more than C per unit move (n = 6); SFT 1e-4: B forgets more than C per unit move (n = 6); SFT 3e-4: B forgets more than C per unit move (n = |
| Mediation 36 (A3.15/A27) | 2026-12-30 11:53 | LR 3e-05: dose rho +0.31 (p 0.06), given pass@1 -0.58 (p 0.00), given pass@64 -0.06 (p 0.72); seed-stratified given pass@1 —; LR 1e-05: dose rho +0.72 (p 0.00), |
| Mediation 36 seed-stratified (A29.4) | 2026-12-30 11:53 | LR 3e-05: within-seed dose rho +0.72 (perm p 0.0001); given pre-RL pass@1 +0.05 (perm p 0.7790); LR 1e-05: within-seed dose rho +0.96 (perm p 0.0001); given pre |
| W7 sign check (A20/A24) | 2026-12-30 12:02 | {"signs": {"A-B@300": {"step": 300, "`track_s`": -0.237548828125, "`track_n`": -0.06722005208333333, "verdict": "same sign as Track N"}, "C-B@300": {"step": 300, "t |
| A32 exploratory checks of the per-unit-move reading | 2026-12-30 16:01 | {"`A32.1_track_s`": {"1e-5": {"fwe": {"n": 3, "diffs": [-8.770044999373283e-05, 2.1051830882523603e-05, 4.72156537050239e-05], "mean": -6.477655135395111e-06, "sd |
| A32/A33 exploratory checks of the per-unit-move reading | 2026-12-30 18:41 | {"`A32.1_track_s`": {"1e-5": {"fwe": {"n": 3, "diffs": [-8.770044999373283e-05, 2.1051830882523603e-05, 4.72156537050239e-05], "mean": -6.477655135395111e-06, "sd |


## 1. 2026-12-29 01:26 — R1 (exploratory: Phase 1 300-step curves, PREREG A3.3)

**Outcome:** continue: another 300 steps

**Inputs** (runs and parameters):

```json
{"spec": {"name": "phase1-set1-main", "arms": {"A": ["results/stage4/sweep/rl-n-s0-A-lr3e-5", "results/stage4/sweep/rl-n-s1-A-lr3e-5", "results/stage4/sweep/rl-n-s2-A-lr3e-5"], "B": ["results/stage4/sweep/rl-n-s0-B-lr1e-5", "results/stage4/sweep/rl-n-s1-B-lr1e-5", "results/stage4/sweep/rl-n-s2-B-lr1e-5"], "C": ["results/stage4/wave2/rl-n-s0-C-lr3e-5", "results/stage4/wave2/rl-n-s1-C-lr3e-5", "results/stage4/wave2/rl-n-s2-C-lr3e-5"], "D": ["results/stage4/wave2/rl-n-s0-D-lr3e-5", "results/stage4/wave2/rl-n-s1-D-lr3e-5", "results/stage4/wave2/rl-n-s2-D-lr3e-5"]}, "pairs": [["B", "A"], ["B", "C"], ["B", "D"], ["C", "A"]]}, "boundary": 300}
```

**Result:**

```json
{
 "set": "phase1-set1-main",
 "boundary": 300,
 "arms": {
  "A": {
   "steps": [
    125,
    150,
    175,
    200,
    225,
    250,
    275,
    300
   ],
   "rise200": 0.075126,
   "range200": 0.066976,
   "sigma_hat": 0.0047514,
   "rise200_ci95": [
    0.060773,
    0.089478
   ],
   "signal_dead": [
    false,
    false,
    false
   ],
   "flat": false
  },
  "B": {
   "steps": [
    125,
    150,
    175,
    200,
    225,
    250,
    275,
    300
   ],
   "rise200": 0.033102,
   "range200": 0.029785,
   "sigma_hat": 0.0028243,
   "rise200_ci95": [
    0.024571,
    0.041634
   ],
   "signal_dead": [
    false,
    false,
    false
   ],
   "flat": false
  },
  "C": {
   "steps": [
    125,
    150,
    175,
    200,
    225,
    250,
    275,
    300
   ],
   "rise200": 0.055114,
   "range200": 0.051432,
   "sigma_hat": 0.0051403,
   "rise200_ci95": [
    0.039587,
    0.070641
   ],
   "signal_dead": [
    false,
    false,
    false
   ],
   "flat": false
  },
  "D": {
   "steps": [
    125,
    150,
    175,
    200,
    225,
    250,
    275,
    300
   ],
   "rise200": 0.038737,
   "range200": 0.043294,
   "sigma_hat": 0.0061078,
   "rise200_ci95": [
    0.020288,
    0.057186
   ],
   "signal_dead": [
    false,
    false,
    false
   ],
   "flat": false
  }
 },
 "pairs": {
  "B-A": {
   "gap": 0.067383,
   "gaprise200": -0.042023,
   "sigma_hat": 0.0022403,
   "settled": false,
   "catch_up_steps": 320.69
  },
  "B-C": {
   "gap": 0.022705,
   "gaprise200": -0.022011,
   "sigma_hat": 0.0029556,
   "settled": false,
   "catch_up_steps": 206.3
  },
  "B-D": {
   "gap": 0.0015462,
   "gaprise200": -0.0056346,
   "sigma_hat": 0.0058806,
   "settled": true,
   "catch_up_steps": 54.883
  },
  "C-A": {
   "gap": 0.044678,
   "gaprise200": -0.020012,
   "sigma_hat": 0.0025746,
   "settled": false,
   "catch_up_steps": 446.51
  }
 },
 "outcome": "continue: another 300 steps",
 "saturated": false
}
```

## 2. 2026-12-29 01:26 — R1 (exploratory: Phase 1 300-step curves, PREREG A3.3)

**Outcome:** continue: another 300 steps

**Inputs** (runs and parameters):

```json
{"spec": {"name": "phase1-set2-x1", "arms": {"A": ["results/stage4/azure/rl-x1-n-s0-A-lr3e-5", "results/stage4/azure/rl-x1-n-s1-A-lr3e-5", "results/stage4/azure/rl-x1-n-s2-A-lr3e-5"], "B": ["results/stage4/azure/rl-x1-n-s0-B-lr1e-5", "results/stage4/azure/rl-x1-n-s1-B-lr1e-5", "results/stage4/azure/rl-x1-n-s2-B-lr1e-5"], "C": ["results/stage4/azure/rl-x1-n-s0-C-lr1e-5", "results/stage4/azure/rl-x1-n-s1-C-lr1e-5", "results/stage4/azure/rl-x1-n-s2-C-lr1e-5"]}, "pairs": [["B", "A"], ["B", "C"], ["C", "A"]]}, "boundary": 300}
```

**Result:**

```json
{
 "set": "phase1-set2-x1",
 "boundary": 300,
 "arms": {
  "A": {
   "steps": [
    125,
    150,
    175,
    200,
    225,
    250,
    275,
    300
   ],
   "rise200": 0.057811,
   "range200": 0.048747,
   "sigma_hat": 0.0091214,
   "rise200_ci95": [
    0.030258,
    0.085364
   ],
   "signal_dead": [
    false,
    false,
    false
   ],
   "flat": false
  },
  "B": {
   "steps": [
    125,
    150,
    175,
    200,
    225,
    250,
    275,
    300
   ],
   "rise200": 0.057268,
   "range200": 0.051595,
   "sigma_hat": 0.0020391,
   "rise200_ci95": [
    0.051109,
    0.063428
   ],
   "signal_dead": [
    false,
    false,
    false
   ],
   "flat": false
  },
  "C": {
   "steps": [
    125,
    150,
    175,
    200,
    225,
    250,
    275,
    300
   ],
   "rise200": 0.08958,
   "range200": 0.080566,
   "sigma_hat": 0.0037554,
   "rise200_ci95": [
    0.078236,
    0.10092
   ],
   "signal_dead": [
    false,
    false,
    false
   ],
   "flat": false
  }
 },
 "pairs": {
  "B-A": {
   "gap": 0.15291,
   "gaprise200": -0.00054253,
   "sigma_hat": 0.010925,
   "settled": true,
   "catch_up_steps": 56370.0
  },
  "B-C": {
   "gap": 0.11906,
   "gaprise200": -0.032312,
   "sigma_hat": 0.0043907,
   "settled": false,
   "catch_up_steps": 736.94
  },
  "C-A": {
   "gap": 0.033854,
   "gaprise200": 0.031769,
   "sigma_hat": 0.0086211,
   "settled": false,
   "catch_up_steps": 213.13
  }
 },
 "outcome": "continue: another 300 steps",
 "saturated": false
}
```

## 3. 2026-12-29 01:58 — R3

**Outcome:** keep the pick; it is interior

**Inputs** (runs and parameters):

```json
{"rule": "r3", "new": ["results/phase15/w3a/rl-p15-w3a-n-s0-A-lr1e-4", "results/phase15/w3a/rl-p15-w3a-n-s1-A-lr1e-4", "results/phase15/w3a/rl-p15-w3a-n-s2-A-lr1e-4"], "base": ["results/stage4/sweep/rl-n-s0-A-lr3e-5", "results/stage4/sweep/rl-n-s1-A-lr3e-5", "results/stage4/sweep/rl-n-s2-A-lr3e-5"], "step": 300}
```

**Result:**

```json
{
 "step": 300,
 "mean_new": 0.68636,
 "mean_base": 0.77596,
 "delta": -0.0896,
 "band": 0.028,
 "outcome": "keep the pick; it is interior"
}
```

## 4. 2026-12-29 04:11 — R3 (C, bound)

**Outcome:** keep the pick; it is interior (determined: holds for any seed-2 value; formal R3 when seed 2 lands)

**Inputs** (runs and parameters):

```json
{"runs_1e-4": ["s0 A100", "s1 AML T4"], "base": "Phase 1 C@3e-5 s0-2"}
```

**Result:**

```json
{
 "seed0_1e-4": 0.7793,
 "seed1_1e-4": 0.33838,
 "mean_3e-5": 0.82064,
 "best_case_mean_1e-4_if_seed2_is_1.0": 0.70589,
 "best_case_delta": -0.11475,
 "band": 0.028,
 "outcome": "keep the pick; it is interior (determined: holds for any seed-2 value; formal R3 when seed 2 lands)"
}
```

## 5. 2026-12-29 05:10 — R7

**Outcome:** G6 pass: Phase 1 CIs stand; decomposition reported

**Inputs** (runs and parameters):

```json
{"rule": "r7", "hw": ["results/stage4/sweep/rl-n-s0-A-lr3e-5:results/phase15/w3b/rl-p15-w3b-n-s0-A-lr3e-5-a100", "results/stage4/sweep/rl-n-s0-B-lr1e-5:results/phase15/w3b/rl-p15-w3b-n-s0-B-lr1e-5-a100"], "rlseed": ["A=results/stage4/sweep/rl-n-s0-A-lr3e-5,results/phase15/w3b/rl-p15-w3b-n-s0-A-lr3e-5-rlseed1,results/phase15/w3b/rl-p15-w3b-n-s0-A-lr3e-5-rlseed2", "B=results/stage4/sweep/rl-n-s0-B-lr1e-5,results/phase15/w3b/rl-p15-w3b-n-s0-B-lr1e-5-rlseed1,results/phase15/w3b/rl-p15-w3b-n-s0-B-lr1e-5-rlseed2"]}
```

**Result:**

```json
{
 "hardware_diffs": {
  "results/stage4/sweep/rl-n-s0-A-lr3e-5|results/phase15/w3b/rl-p15-w3b-n-s0-A-lr3e-5-a100": 0.0012207,
  "results/stage4/sweep/rl-n-s0-B-lr1e-5|results/phase15/w3b/rl-p15-w3b-n-s0-B-lr1e-5-a100": -0.0029297
 },
 "rl_seed": {
  "A": {
   "finals": [
    0.78613,
    0.79224,
    0.78735
   ],
   "sd": 0.0032297
  },
  "B": {
   "finals": [
    0.84937,
    0.84424,
    0.84888
   ],
   "sd": 0.0028296
  }
 },
 "pooled_rl_var": 9.2189e-06,
 "fail": false,
 "outcome": "G6 pass: Phase 1 CIs stand; decomposition reported"
}
```

## 6. 2026-12-29 05:54 — R3

**Outcome:** keep the pick; it is interior

**Inputs** (runs and parameters):

```json
{"rule": "r3", "new": ["results/phase15/w3a/rl-p15-w3a-n-s0-C-lr1e-4", "results/phase15/w3a/rl-p15-w3a-n-s1-C-lr1e-4", "results/phase15/w3a/rl-p15-w3a-n-s2-C-lr1e-4"], "base": ["results/stage4/wave2/rl-n-s0-C-lr3e-5", "results/stage4/wave2/rl-n-s1-C-lr3e-5", "results/stage4/wave2/rl-n-s2-C-lr3e-5"], "step": 300}
```

**Result:**

```json
{
 "step": 300,
 "mean_new": 0.63241,
 "mean_base": 0.82064,
 "delta": -0.18823,
 "band": 0.028,
 "outcome": "keep the pick; it is interior"
}
```

## 7. 2026-12-29 05:59 — R3 (D, partial bound)

**Outcome:** 1e-4 cannot win for any seed-1 value; 'keep 3e-5' unless seed 1 reaches 0.935 (no D run has); downstream D LRs use 3e-5, formal R3 when seed 1 lands

**Inputs** (runs and parameters):

```json
{"runs_1e-4": ["s0 Colab T4", "s2 Colab T4"], "base": "Phase 1 D@3e-5 s0-2", "pending": "s1 (Azure T4)"}
```

**Result:**

```json
{
 "seed0_1e-4": 0.765,
 "seed2_1e-4": 0.741,
 "mean_3e-5": 0.8418,
 "band": 0.028,
 "switch_to_1e-4_possible": false,
 "s1_needed_to_leave_keep": 0.935,
 "outcome": "1e-4 cannot win for any seed-1 value; 'keep 3e-5' unless seed 1 reaches 0.935 (no D run has); downstream D LRs use 3e-5, formal R3 when seed 1 lands"
}
```

## 8. 2026-12-29 06:15 — R4 (W4 OOD freeze)

**Outcome:** R4 kept 0 of 5 kinds: no size has A's pass@64 >= 0.10 (pass@1 <= 0.008 everywhere; 50-70% of samples hit 256 tokens without the marker). No frozen OOD config; W4 RL not started. Next step under methods review (A17).

**Inputs** (runs and parameters):

```json
{"arms": {"A": "results/phase15/w4/p15-w4-calib-n-s0-A/calib", "C": "results/phase15/w4/p15-w4-calib-n-s0-C/calib", "B": "results/phase15/w4/p15-w4-calib-n-s0-B/calib"}}
```

**Result:**

```json
{
 "kept": [],
 "decisions": {
  "gcd": {
   "discarded": true,
   "reason": "A's pass@64 < 0.05 at every size: too hard for 81M models",
   "max_A_pass64": 0.03125,
   "max_B_pass64": 0.0
  },
  "base": {
   "discarded": true,
   "reason": "A's pass@64 < 0.05 at every size: too hard for 81M models",
   "max_A_pass64": 0.0,
   "max_B_pass64": 0.0
  },
  "mod": {
   "discarded": true,
   "reason": "no size with A's pass@64 >= 0.1 (and none with all < 0.05)",
   "max_A_pass64": 0.0625,
   "max_B_pass64": 0.125
  },
  "reverse": {
   "discarded": true,
   "reason": "A's pass@64 < 0.05 at every size: too hard for 81M models",
   "max_A_pass64": 0.0,
   "max_B_pass64": 0.0
  },
  "dedupe": {
   "discarded": true,
   "reason": "no size with A's pass@64 >= 0.1 (and none with all < 0.05)",
   "max_A_pass64": 0.0625,
   "max_B_pass64": 0.1875
  }
 },
 "max_C_pass64": {
  "gcd": 0.09375,
  "base": 0.0,
  "mod": 0.34375,
  "reverse": 0.0,
  "dedupe": 0.28125
 },
 "outcome": "R4 kept 0 of 5 kinds: no size has A's pass@64 >= 0.10 (pass@1 <= 0.008 everywhere; 50-70% of samples hit 256 tokens without the marker). No frozen OOD config; W4 RL not started. Next step under methods review (A17)."
}
```

## 9. 2026-12-29 06:42 — R1

**Outcome:** continue: another 300 steps

**Inputs** (runs and parameters):

```json
{"set": "w3c-set1", "boundary": 300, "runs": ["rl-p15-w3c-n-s0-A-lr3e-5", "rl-p15-w3c-n-s1-A-lr3e-5", "rl-p15-w3c-n-s2-A-lr3e-5", "rl-p15-w3c-n-s0-B-lr1e-5", "rl-p15-w3c-n-s1-B-lr1e-5", "rl-p15-w3c-n-s2-B-lr1e-5", "rl-p15-w3c-n-s0-C-lr3e-5", "rl-p15-w3c-n-s1-C-lr3e-5", "rl-p15-w3c-n-s2-C-lr3e-5"]}
```

**Result:**

```json
{
 "set": "w3c-set1",
 "boundary": 300,
 "arms": {
  "A": {
   "steps": [
    125,
    150,
    175,
    200,
    225,
    250,
    275,
    300
   ],
   "rise200": 0.068824,
   "range200": 0.061605,
   "sigma_hat": 0.007866,
   "rise200_ci95": [
    0.045064,
    0.092585
   ],
   "signal_dead": [
    false,
    false,
    false
   ],
   "flat": false
  },
  "B": {
   "steps": [
    125,
    150,
    175,
    200,
    225,
    250,
    275,
    300
   ],
   "rise200": 0.035234,
   "range200": 0.034261,
   "sigma_hat": 0.0041357,
   "rise200_ci95": [
    0.022741,
    0.047726
   ],
   "signal_dead": [
    false,
    false,
    false
   ],
   "flat": false
  },
  "C": {
   "steps": [
    125,
    150,
    175,
    200,
    225,
    250,
    275,
    300
   ],
   "rise200": 0.058439,
   "range200": 0.045654,
   "sigma_hat": 0.0054894,
   "rise200_ci95": [
    0.041857,
    0.07502
   ],
   "signal_dead": [
    false,
    false,
    false
   ],
   "flat": false
  }
 },
 "pairs": {
  "B-A": {
   "gap": 0.071615,
   "gaprise200": -0.033591,
   "sigma_hat": 0.0046542,
   "settled": false,
   "catch_up_steps": 426.4
  },
  "B-C": {
   "gap": 0.02596,
   "gaprise200": -0.023205,
   "sigma_hat": 0.0055027,
   "settled": false,
   "catch_up_steps": 223.75
  },
  "C-A": {
   "gap": 0.045654,
   "gaprise200": -0.010386,
   "sigma_hat": 0.0078589,
   "settled": false,
   "catch_up_steps": 879.18
  }
 },
 "outcome": "continue: another 300 steps",
 "saturated": false
}
```

## 10. 2026-12-29 08:47 — R8

**Inputs** (runs and parameters):

```json
{"w2": "/home/vivek/Desktop/cooldown-rl-phase1/results/phase15/w2", "runs": 36}
```

**Result:**

```json
{
 "A": {
  "lr": 0.0001,
  "seed_mean_pass1_300": {
   "1e-05": 0.71794,
   "3e-05": 0.78605,
   "1e-04": 0.80151
  },
  "note": "1e-4 wins: 3e-4 is added once"
 },
 "B": {
  "lr": 3e-05,
  "seed_mean_pass1_300": {
   "1e-05": 0.84399,
   "3e-05": 0.86108,
   "1e-04": 0.81372
  },
  "note": "interior"
 },
 "C": {
  "lr": 3e-05,
  "seed_mean_pass1_300": {
   "1e-05": 0.77889,
   "3e-05": 0.8326,
   "1e-04": 0.83049
  },
  "note": "interior"
 },
 "D": {
  "lr": 3e-05,
  "seed_mean_pass1_300": {
   "1e-05": 0.82015,
   "3e-05": 0.84774,
   "1e-04": 0.82275
  },
  "note": "interior"
 }
}
```

## 11. 2026-12-29 08:47 — G3

**Outcome:** G3 FAIL: B's extra forgetting at matched accuracy is not > 2 paired-seed sd

**Inputs** (runs and parameters):

```json
{"w2": "/home/vivek/Desktop/cooldown-rl-phase1/results/phase15/w2", "picks": {"A": 0.0001, "B": 3e-05, "C": 3e-05, "D": 3e-05}}
```

**Result:**

```json
{
 "per_seed": [
  {
   "seed": 0,
   "a_star": 0.82666,
   "A": {
    "forget_matched": null,
    "forget_300": 0.0082554,
    "gain": 0.57764,
    "kl_300": 0.018632,
    "update_norm_300": 8.849
   },
   "B": {
    "forget_matched": 0.00076136,
    "forget_300": 0.0019732,
    "gain": 0.1521,
    "kl_300": 0.0027631,
    "update_norm_300": 3.0103
   },
   "C": {
    "forget_matched": 0.0015552,
    "forget_300": 0.0015552,
    "gain": 0.45972,
    "kl_300": 0.013753,
    "update_norm_300": 3.8523
   },
   "D": {
    "forget_matched": 0.00070843,
    "forget_300": 0.001047,
    "gain": 0.24341,
    "kl_300": 0.0046574,
    "update_norm_300": 3.4876
   }
  },
  {
   "seed": 1,
   "a_star": 0.84326,
   "A": {
    "forget_matched": null,
    "forget_300": 0.0053541,
    "gain": 0.59326,
    "kl_300": 0.022765,
    "update_norm_300": 9.3674
   },
   "B": {
    "forget_matched": 0.00088557,
    "forget_300": 0.001909,
    "gain": 0.092773,
    "kl_300": 0.0021829,
    "update_norm_300": 3.0553
   },
   "C": {
    "forget_matched": 0.0019822,
    "forget_300": 0.0019822,
    "gain": 0.48364,
    "kl_300": 0.012501,
    "update_norm_300": 3.9498
   },
   "D": {
    "forget_matched": 0.00020152,
    "forget_300": 0.00072869,
    "gain": 0.15552,
    "kl_300": 0.0031708,
    "update_norm_300": 3.423
   }
  },
  {
   "seed": 2,
   "a_star": 0.82788,
   "A": {
    "forget_matched": null,
    "forget_300": 0.00843,
    "gain": 0.59692,
    "kl_300": 0.024054,
    "update_norm_300": 9.3624
   },
   "B": {
    "forget_matched": 0.0015447,
    "forget_300": 0.0021763,
    "gain": 0.16602,
    "kl_300": 0.0025721,
    "update_norm_300": 3.3411
   },
   "C": {
    "forget_matched": 0.0024401,
    "forget_300": 0.0024401,
    "gain": 0.51709,
    "kl_300": 0.017258,
    "update_norm_300": 4.1811
   },
   "D": {
    "forget_matched": 0.00091026,
    "forget_300": 0.0011262,
    "gain": 0.21704,
    "kl_300": 0.0042494,
    "update_norm_300": 3.761
   }
  }
 ],
 "forget_B_minus_C_matched": {
  "diffs": [
   -0.00079389,
   -0.0010966,
   -0.00089541
  ],
  "mean": -0.00092863,
  "sd": 0.00015406,
  "n": 3,
  "exceeds_2sd": false
 },
 "forget_B_minus_C_steps300": {
  "diffs": [
   0.00041794,
   -7.3162e-05,
   -0.00026375
  ],
  "mean": 2.7007e-05,
  "sd": 0.00035171,
  "n": 3,
  "exceeds_2sd": false
 },
 "gain_B_minus_C": {
  "diffs": [
   -0.30762,
   -0.39087,
   -0.35107
  ],
  "mean": -0.34985,
  "sd": 0.041639,
  "ci95": [
   -0.4533,
   -0.24641
  ],
  "le0_or_within_noise": true
 },
 "pass": false,
 "outcome": "G3 FAIL: B's extra forgetting at matched accuracy is not > 2 paired-seed sd"
}
```

## 12. 2026-12-29 09:09 — R3

**Outcome:** keep the pick; it is interior

**Inputs** (runs and parameters):

```json
{"rule": "r3", "new": ["results/phase15/w3a/rl-p15-w3a-n-s0-D-lr1e-4", "results/phase15/w3a/rl-p15-w3a-n-s1-D-lr1e-4", "results/phase15/w3a/rl-p15-w3a-n-s2-D-lr1e-4"], "base": ["results/stage4/wave2/rl-n-s0-D-lr3e-5", "results/stage4/wave2/rl-n-s1-D-lr3e-5", "results/stage4/wave2/rl-n-s2-D-lr3e-5"], "step": 300}
```

**Result:**

```json
{
 "step": 300,
 "mean_new": 0.76326,
 "mean_base": 0.8418,
 "delta": -0.078532,
 "band": 0.028,
 "outcome": "keep the pick; it is interior"
}
```

## 13. 2026-12-29 09:31 — R1

**Outcome:** continue: another 300 steps

**Inputs** (runs and parameters):

```json
{"set": "w3c-set1", "boundary": 600, "runs": ["rl-p15-w3c-n-s0-A-lr3e-5", "rl-p15-w3c-n-s1-A-lr3e-5", "rl-p15-w3c-n-s2-A-lr3e-5", "rl-p15-w3c-n-s0-B-lr1e-5", "rl-p15-w3c-n-s1-B-lr1e-5", "rl-p15-w3c-n-s2-B-lr1e-5", "rl-p15-w3c-n-s0-C-lr3e-5", "rl-p15-w3c-n-s1-C-lr3e-5", "rl-p15-w3c-n-s2-C-lr3e-5"]}
```

**Result:**

```json
{
 "set": "w3c-set1",
 "boundary": 600,
 "arms": {
  "A": {
   "steps": [
    425,
    450,
    475,
    500,
    525,
    550,
    575,
    600
   ],
   "rise200": 0.027049,
   "range200": 0.03182,
   "sigma_hat": 0.0082016,
   "rise200_ci95": [
    0.0022751,
    0.051823
   ],
   "signal_dead": [
    false,
    false,
    false
   ],
   "flat": false
  },
  "B": {
   "steps": [
    425,
    450,
    475,
    500,
    525,
    550,
    575,
    600
   ],
   "rise200": 0.015672,
   "range200": 0.018555,
   "sigma_hat": 0.0040743,
   "rise200_ci95": [
    0.0033644,
    0.027979
   ],
   "signal_dead": [
    false,
    false,
    false
   ],
   "flat": false
  },
  "C": {
   "steps": [
    425,
    450,
    475,
    500,
    525,
    550,
    575,
    600
   ],
   "rise200": 0.026243,
   "range200": 0.03304,
   "sigma_hat": 0.0075653,
   "rise200_ci95": [
    0.0033911,
    0.049095
   ],
   "signal_dead": [
    false,
    false,
    false
   ],
   "flat": false
  }
 },
 "pairs": {
  "B-A": {
   "gap": 0.047526,
   "gaprise200": -0.011378,
   "sigma_hat": 0.0071867,
   "settled": false,
   "catch_up_steps": 835.42
  },
  "B-C": {
   "gap": 0.010579,
   "gaprise200": -0.010572,
   "sigma_hat": 0.0064322,
   "settled": false,
   "catch_up_steps": 200.15
  },
  "C-A": {
   "gap": 0.036947,
   "gaprise200": -0.00080605,
   "sigma_hat": 0.0078642,
   "settled": true,
   "catch_up_steps": 9167.3
  }
 },
 "outcome": "continue: another 300 steps",
 "saturated": false
}
```

## 14. 2026-12-29 09:31 — R1

**Outcome:** continue: another 300 steps

**Inputs** (runs and parameters):

```json
{"set": "w3c-set1", "boundary": 900, "runs": ["rl-p15-w3c-n-s0-A-lr3e-5", "rl-p15-w3c-n-s1-A-lr3e-5", "rl-p15-w3c-n-s2-A-lr3e-5", "rl-p15-w3c-n-s0-B-lr1e-5", "rl-p15-w3c-n-s1-B-lr1e-5", "rl-p15-w3c-n-s2-B-lr1e-5", "rl-p15-w3c-n-s0-C-lr3e-5", "rl-p15-w3c-n-s1-C-lr3e-5", "rl-p15-w3c-n-s2-C-lr3e-5"]}
```

**Result:**

```json
{
 "set": "w3c-set1",
 "boundary": 900,
 "arms": {
  "A": {
   "steps": [
    725,
    750,
    775,
    800,
    825,
    850,
    875,
    900
   ],
   "rise200": 0.013005,
   "range200": 0.01888,
   "sigma_hat": 0.0044253,
   "rise200_ci95": [
    -0.00036196,
    0.026373
   ],
   "signal_dead": [
    false,
    false,
    false
   ],
   "flat": false
  },
  "B": {
   "steps": [
    725,
    750,
    775,
    800,
    825,
    850,
    875,
    900
   ],
   "rise200": 0.01602,
   "range200": 0.012288,
   "sigma_hat": 0.001971,
   "rise200_ci95": [
    0.010067,
    0.021974
   ],
   "signal_dead": [
    false,
    false,
    false
   ],
   "flat": false
  },
  "C": {
   "steps": [
    725,
    750,
    775,
    800,
    825,
    850,
    875,
    900
   ],
   "rise200": 0.019516,
   "range200": 0.020508,
   "sigma_hat": 0.0055734,
   "rise200_ci95": [
    0.0026805,
    0.036351
   ],
   "signal_dead": [
    false,
    false,
    false
   ],
   "flat": false
  }
 },
 "pairs": {
  "B-A": {
   "gap": 0.029867,
   "gaprise200": 0.0030149,
   "sigma_hat": 0.0043349,
   "settled": true,
   "catch_up_steps": 1981.2
  },
  "B-C": {
   "gap": -0.0050456,
   "gaprise200": -0.0034955,
   "sigma_hat": 0.0051977,
   "settled": true,
   "catch_up_steps": 288.69
  },
  "C-A": {
   "gap": 0.034912,
   "gaprise200": 0.0065104,
   "sigma_hat": 0.0031693,
   "settled": true,
   "catch_up_steps": 1072.5
  }
 },
 "outcome": "continue: another 300 steps",
 "saturated": false
}
```

## 15. 2026-12-29 10:02 — R8 (update: A's three 3e-4 runs in)

**Inputs** (runs and parameters):

```json
{"w2": "/home/vivek/Desktop/cooldown-rl-phase1/results/phase15/w2", "runs": 39}
```

**Result:**

```json
{
 "A": {
  "lr": 0.0001,
  "seed_mean_pass1_300": {
   "1e-05": 0.71794,
   "3e-05": 0.78605,
   "1e-04": 0.80151,
   "3e-04": 0.68107
  },
  "note": "interior"
 },
 "B": {
  "lr": 3e-05,
  "seed_mean_pass1_300": {
   "1e-05": 0.84399,
   "3e-05": 0.86108,
   "1e-04": 0.81372
  },
  "note": "interior"
 },
 "C": {
  "lr": 3e-05,
  "seed_mean_pass1_300": {
   "1e-05": 0.77889,
   "3e-05": 0.8326,
   "1e-04": 0.83049
  },
  "note": "interior"
 },
 "D": {
  "lr": 3e-05,
  "seed_mean_pass1_300": {
   "1e-05": 0.82015,
   "3e-05": 0.84774,
   "1e-04": 0.82275
  },
  "note": "interior"
 }
}
```

## 16. 2026-12-29 10:15 — R1

**Outcome:** continue: another 300 steps

**Inputs** (runs and parameters):

```json
{"set": "w3c-set1", "boundary": 1200, "runs": ["rl-p15-w3c-n-s0-A-lr3e-5", "rl-p15-w3c-n-s1-A-lr3e-5", "rl-p15-w3c-n-s2-A-lr3e-5", "rl-p15-w3c-n-s0-B-lr1e-5", "rl-p15-w3c-n-s1-B-lr1e-5", "rl-p15-w3c-n-s2-B-lr1e-5", "rl-p15-w3c-n-s0-C-lr3e-5", "rl-p15-w3c-n-s1-C-lr3e-5", "rl-p15-w3c-n-s2-C-lr3e-5"]}
```

**Result:**

```json
{
 "set": "w3c-set1",
 "boundary": 1200,
 "arms": {
  "A": {
   "steps": [
    1025,
    1050,
    1075,
    1100,
    1125,
    1150,
    1175,
    1200
   ],
   "rise200": 0.024809,
   "range200": 0.027344,
   "sigma_hat": 0.0056448,
   "rise200_ci95": [
    0.0077585,
    0.04186
   ],
   "signal_dead": [
    false,
    false,
    false
   ],
   "flat": false
  },
  "B": {
   "steps": [
    1025,
    1050,
    1075,
    1100,
    1125,
    1150,
    1175,
    1200
   ],
   "rise200": 0.012757,
   "range200": 0.014242,
   "sigma_hat": 0.0037276,
   "rise200_ci95": [
    0.0014975,
    0.024017
   ],
   "signal_dead": [
    false,
    false,
    false
   ],
   "flat": false
  },
  "C": {
   "steps": [
    1025,
    1050,
    1075,
    1100,
    1125,
    1150,
    1175,
    1200
   ],
   "rise200": 0.024631,
   "range200": 0.024984,
   "sigma_hat": 0.006882,
   "rise200_ci95": [
    0.0038429,
    0.045419
   ],
   "signal_dead": [
    false,
    false,
    false
   ],
   "flat": false
  }
 },
 "pairs": {
  "B-A": {
   "gap": 0.019857,
   "gaprise200": -0.012052,
   "sigma_hat": 0.0058936,
   "settled": false,
   "catch_up_steps": 329.52
  },
  "B-C": {
   "gap": -0.0030111,
   "gaprise200": -0.011874,
   "sigma_hat": 0.0062948,
   "settled": false,
   "catch_up_steps": 50.718
  },
  "C-A": {
   "gap": 0.022868,
   "gaprise200": -0.00017826,
   "sigma_hat": 0.006871,
   "settled": true,
   "catch_up_steps": 25657.0
  }
 },
 "outcome": "continue: another 300 steps",
 "saturated": false
}
```

## 17. 2026-12-29 11:45 — A18 probe (exploratory; cannot change G3)

**Outcome:** not reproduced at 81M up to the largest |dtheta| reached

**Inputs** (runs and parameters):

```json
{"rule": "PREREG A18 reading, fixed before data", "runs": "w2x B, C x seeds 0-2 at 3e-4; W2 B, C at 1e-4"}
```

**Result:**

```json
{
 "B_minus_C_dfwe_matched_steps": {
  "1e-4": {
   "diffs": [
    0.0025941,
    0.0042441,
    0.0013054
   ],
   "mean": 0.0027145,
   "sd": 0.0014731
  },
  "3e-4": {
   "diffs": [
    0.0047428,
    0.022306,
    0.033625
   ],
   "mean": 0.020225,
   "sd": 0.014553
  }
 },
 "outcome": "not reproduced at 81M up to the largest |dtheta| reached",
 "descriptive": "B - C forgetting is positive on every seed at 1e-4 (+0.0027 +- 0.0015) and 3e-4 (+0.020 +- 0.015), ~0 at 3e-5: the published direction appears at larger moves, below the 2-sd bar with n = 3"
}
```

## 18. 2026-12-29 11:46 — A18.3 G3 statistics on W4 OOD SFT (exploratory)

**Outcome:** no excess forgetting for B on OOD either (B - C -0.0002 +- 0.0025 at matched accuracy) at moves of KL ~2, |dtheta| ~10; B's gain +0.027 +- 0.022

**Inputs** (runs and parameters):

```json
{"runs": "W4 SFT A 1e-4, B 3e-5, C 3e-5 x seeds 0-2 on gcd 2 + base 4"}
```

**Result:**

```json
{
 "forget_matched_B_minus_C": {
  "diffs": [
   -0.00013207,
   -0.0027365,
   0.002175
  ],
  "mean": -0.0002312,
  "sd": 0.0024572
 },
 "forget_300_B_minus_C": {
  "diffs": [
   -1.9689e-05,
   -0.0027093,
   0.0022901
  ],
  "mean": -0.00014628,
  "sd": 0.0025021
 },
 "gain_B_minus_C": {
  "diffs": [
   0.02832,
   0.005127,
   0.04834
  ],
  "mean": 0.027262,
  "sd": 0.021626
 },
 "outcome": "no excess forgetting for B on OOD either (B - C -0.0002 +- 0.0025 at matched accuracy) at moves of KL ~2, |dtheta| ~10; B's gain +0.027 +- 0.022"
}
```

## 19. 2026-12-29 12:19 — R1

**Outcome:** stop: saturated

**Inputs** (runs and parameters):

```json
{"set": "w3c-set1", "boundary": 1500, "runs": ["rl-p15-w3c-n-s0-A-lr3e-5", "rl-p15-w3c-n-s1-A-lr3e-5", "rl-p15-w3c-n-s2-A-lr3e-5", "rl-p15-w3c-n-s0-B-lr1e-5", "rl-p15-w3c-n-s1-B-lr1e-5", "rl-p15-w3c-n-s2-B-lr1e-5", "rl-p15-w3c-n-s0-C-lr3e-5", "rl-p15-w3c-n-s1-C-lr3e-5", "rl-p15-w3c-n-s2-C-lr3e-5"]}
```

**Result:**

```json
{
 "set": "w3c-set1",
 "boundary": 1500,
 "arms": {
  "A": {
   "steps": [
    1325,
    1350,
    1375,
    1400,
    1425,
    1450,
    1475,
    1500
   ],
   "rise200": 0.0060221,
   "range200": 0.012533,
   "sigma_hat": 0.0045327,
   "rise200_ci95": [
    -0.0076694,
    0.019714
   ],
   "signal_dead": [
    false,
    false,
    false
   ],
   "flat": true
  },
  "B": {
   "steps": [
    1325,
    1350,
    1375,
    1400,
    1425,
    1450,
    1475,
    1500
   ],
   "rise200": 0.0064329,
   "range200": 0.01001,
   "sigma_hat": 0.0029536,
   "rise200_ci95": [
    -0.0024888,
    0.015355
   ],
   "signal_dead": [
    false,
    false,
    false
   ],
   "flat": true
  },
  "C": {
   "steps": [
    1325,
    1350,
    1375,
    1400,
    1425,
    1450,
    1475,
    1500
   ],
   "rise200": 0.007642,
   "range200": 0.014404,
   "sigma_hat": 0.0044523,
   "rise200_ci95": [
    -0.0058069,
    0.021091
   ],
   "signal_dead": [
    false,
    false,
    false
   ],
   "flat": true
  }
 },
 "pairs": {
  "B-A": {
   "gap": 0.01709,
   "gaprise200": 0.00041078,
   "sigma_hat": 0.0052277,
   "settled": true,
   "catch_up_steps": 8320.8
  },
  "B-C": {
   "gap": -0.0061035,
   "gaprise200": -0.0012091,
   "sigma_hat": 0.0065271,
   "settled": true,
   "catch_up_steps": 1009.6
  },
  "C-A": {
   "gap": 0.023193,
   "gaprise200": 0.0016199,
   "sigma_hat": 0.0067291,
   "settled": true,
   "catch_up_steps": 2863.6
  }
 },
 "outcome": "stop: saturated",
 "saturated": true
}
```

## 20. 2026-12-29 12:20 — R2 (W3c set 1, all boundaries; applied after the runs, A20)

**Outcome:** no collapse: no rescue

**Inputs** (runs and parameters):

```json
{"runs": ["rl-p15-w3c-n-s0-A-lr3e-5", "rl-p15-w3c-n-s1-A-lr3e-5", "rl-p15-w3c-n-s2-A-lr3e-5", "rl-p15-w3c-n-s0-B-lr1e-5", "rl-p15-w3c-n-s1-B-lr1e-5", "rl-p15-w3c-n-s2-B-lr1e-5", "rl-p15-w3c-n-s0-C-lr3e-5", "rl-p15-w3c-n-s1-C-lr3e-5", "rl-p15-w3c-n-s2-C-lr3e-5"]}
```

**Result:**

```json
{
 "checked": 45,
 "collapsed": [],
 "outcome": "no collapse: no rescue"
}
```

## 21. 2026-12-29 12:20 — G4

**Outcome:** G4 PASS: final pass@1 explained by pre-RL pass@64 for every arm (head-start reading stands)

**Inputs** (runs and parameters):

```json
{"set": "w3c-set1", "saturation_step": 1500}
```

**Result:**

```json
{
 "saturation_step": 1500,
 "saturated": true,
 "fit": {
  "intercept": 2.2108,
  "slope": 0.048109
 },
 "arms": {
  "A": {
   "y_mean": 0.89811,
   "y_sd": 0.015743,
   "residual": -0.009636,
   "band": 0.023615,
   "within": true,
   "pass64_mean": 0.82422
  },
  "B": {
   "y_mean": 0.9152,
   "y_sd": 0.012827,
   "residual": -0.0053309,
   "band": 0.01924,
   "within": true,
   "pass64_mean": 0.99284
  },
  "C": {
   "y_mean": 0.92131,
   "y_sd": 0.017925,
   "residual": 0.011346,
   "band": 0.026887,
   "within": true,
   "pass64_mean": 0.88932
  }
 },
 "B_minus_A": 0.01709,
 "B_minus_A_settled_at_last_R1": true,
 "C_minus_A": 0.023193,
 "B_minus_C": -0.0061035,
 "outcome": "G4 PASS: final pass@1 explained by pre-RL pass@64 for every arm (head-start reading stands)"
}
```

## 22. 2026-12-29 19:39 — Mediation (A5.15/A9.3)

**Inputs** (runs and parameters):

```json
{"points": "Phase 1, 6 doses x 3 seeds, per LR"}
```

**Result:**

```json
{
 "3e-05": {
  "n": 18,
  "raw_spearman": {
   "rho": 0.41696,
   "df": 16,
   "p": 0.085172
  },
  "partial_given_pass1": {
   "rho": -0.51014,
   "t": -2.2971,
   "df": 15,
   "p": 0.036425
  },
  "partial_given_pass64": {
   "rho": -0.13694,
   "t": -0.53543,
   "df": 15,
   "p": 0.6002
  }
 },
 "1e-05": {
  "n": 18,
  "raw_spearman": {
   "rho": 0.83079,
   "df": 16,
   "p": 1.9584e-05
  },
  "partial_given_pass1": {
   "rho": -0.048561,
   "t": -0.1883,
   "df": 15,
   "p": 0.85317
  },
  "partial_given_pass64": {
   "rho": 0.5912,
   "t": 2.839,
   "df": 15,
   "p": 0.01244
  }
 }
}
```

## 23. 2026-12-30 00:51 — G2

**Outcome:** FAIL

**Inputs** (runs and parameters):

```json
{"w1": "/home/vivek/Desktop/cooldown-rl-phase1/results/phase15/w1", "runs": 86}
```

**Result:**

```json
{
 "outcome": "FAIL",
 "verdict": "FAIL",
 "below_0.02": {
  "A": true,
  "B": true,
  "C": true,
  "D": true
 },
 "pairs": {
  "A-B": {
   "diff": 0.0037675,
   "bound": 0.00098902,
   "within": false
  },
  "A-C": {
   "diff": -2.2297e-05,
   "bound": 0.0020876,
   "within": true
  },
  "A-D": {
   "diff": 0.0016317,
   "bound": 0.0012871,
   "within": false
  },
  "B-C": {
   "diff": -0.0037898,
   "bound": 0.0018413,
   "within": false
  },
  "B-D": {
   "diff": -0.0021358,
   "bound": 0.00082999,
   "within": false
  },
  "C-D": {
   "diff": 0.001654,
   "bound": 0.0020171,
   "within": true
  }
 },
 "arms": {
  "A": {
   "mean": 0.0046774,
   "sd": 0.00069747,
   "n": 3
  },
  "B": {
   "mean": 0.0009099,
   "sd": 5.1094e-05,
   "n": 3
  },
  "C": {
   "mean": 0.0046997,
   "sd": 0.001301,
   "n": 3
  },
  "D": {
   "mean": 0.0030457,
   "sd": 0.00058467,
   "n": 3
  }
 }
}
```
