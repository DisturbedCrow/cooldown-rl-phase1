# 7. Forgetting at a matched move — RL (W1, A29.2, A32.2, A33)

*At the same RL LR, the constant-LR C moves further in weight space than B (step-300 ‖Δθ‖ at 1e-5: C 1.98–2.10, B 1.53–1.64), so matched-LR comparisons mix a move-size effect with a per-unit-move effect. A32.2 and A33.1 therefore ran C at an LR chosen so its step-300 norm matches B's; A33.2 reads C at B's norm between two of C's finals.*

![RL: forgetting against distance moved, per seed](https://raw.githubusercontent.com/DisturbedCrow/cooldown-rl-phase1/master/analysis/phase15/fig/review/06_rl_forgetting_vs_move.png)

*At the same RL LR the constant-LR C moves further than B, so matched-LR comparisons mix two effects. Read vertically at a fixed ‖Δθ‖: B's line lies above C's.* Data: `results/phase15/w1/w1_table.json`, `results/phase15/w1b`, `results/phase15/w1c`, `results/phase15/w6m`, `steps.jsonl of each run (update_norm at step 300)`. Script: [`analysis/phase15/review_figs.py`](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/phase15/review_figs.py).

![RL: forgetting against distance moved, per seed (‖Δθ‖ ≤ 5)](https://raw.githubusercontent.com/DisturbedCrow/cooldown-rl-phase1/master/analysis/phase15/fig/review/07_rl_forgetting_vs_move_zoom.png)

*At the same RL LR the constant-LR C moves further than B, so matched-LR comparisons mix two effects. Read vertically at a fixed ‖Δθ‖: B's line lies above C's.* Data: `results/phase15/w1/w1_table.json`, `results/phase15/w1b`, `results/phase15/w1c`, `results/phase15/w6m`, `steps.jsonl of each run (update_norm at step 300)`. Script: [`analysis/phase15/review_figs.py`](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/phase15/review_figs.py).

*From [analysis/phase15/ROBUST.md](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/phase15/ROBUST.md) (RL sections, unchanged):*

## RL: B − C forgetting (W1's measurement of the step-300 finals)

| comparison | B − C Δ `val_fwe` |
| --- | --- |
| matched RL LR 3e-05 | +0.0022 ± 0.0010 (n 6, 6/6 > 0, one-sided p 0.001; 95% CI [+0.0012, +0.0033]; 2-sd rule met) |
| matched RL LR 1e-05 | +0.0001 ± 0.0004 (n 6, 5/6 > 0, one-sided p 0.201; 95% CI [-0.0002, +0.0005]; 2-sd rule not met) |
| matched RL LR 1e-04 | +0.0099 ± 0.0111 (n 6, 5/6 > 0, one-sided p 0.040; 95% CI [-0.0017, +0.0216]; 2-sd rule not met); no RL gain: seed 1 C |
| matched update norm at RL LR 3e-5 (C interpolated between its 1e-5 and 3e-5 finals) | +0.0029 ± 0.0007 (n 6, 6/6 > 0, one-sided p < 0.001; 95% CI [+0.0021, +0.0036]; 2-sd rule met) |

## RL at a directly matched move (A32.2): B @ 3e-5 vs C @ 2.6e-5

B − C Δ `val_fwe`: +0.0030 ± 0.0005 (n 6, 6/6 > 0, one-sided p < 0.001; 95% CI [+0.0024, +0.0036]; 2-sd rule met). Reading: B forgets more than C at a matched RL move (n = 6).

| seed | ‖Δθ‖ B / C | Δ `val_fwe` B | Δ `val_fwe` C | B − C | C gained no RL accuracy |
| --- | --- | --- | --- | --- | --- |
| 0 | 3.68 / 3.79 | +0.0061 | +0.0031 | +0.0030 |  |
| 1 | 3.88 / 3.87 | +0.0067 | +0.0037 | +0.0030 |  |
| 2 | 4.04 / 4.10 | +0.0067 | +0.0041 | +0.0026 |  |
| 3 | 3.90 / 3.85 | +0.0062 | +0.0029 | +0.0034 |  |
| 4 | 3.93 / 3.83 | +0.0069 | +0.0031 | +0.0038 |  |
| 5 | 3.72 / 3.96 | +0.0044 | +0.0022 | +0.0022 |  |

## RL at a matched small move (A33.1): B @ 1e-5 vs C @ 7e-6

B − C Δ `val_fwe` (primary): +0.0005 ± 0.0003 (n 6, 6/6 > 0, one-sided p 0.002; 95% CI [+0.0003, +0.0008]; 2-sd rule met). Reading: B forgets more than C at a matched small RL move (n = 6). Beside it, C linear in norm between its 7e-6 and 1e-5 finals, read at B's norm: +0.0005 ± 0.0003 (n 6, 6/6 > 0, one-sided p 0.002; 95% CI [+0.0003, +0.0008]; 2-sd rule not met).

| seed | ‖Δθ‖ B / C | Δ `val_fwe` B | Δ `val_fwe` C | B − C | B − C (C at B's norm) | C gained no RL accuracy |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 1.53 / 1.57 | +0.0010 | +0.0005 | +0.0005 | +0.0005 (extrapolated) |  |
| 1 | 1.55 / 1.56 | +0.0009 | +0.0007 | +0.0001 | +0.0001 (extrapolated) |  |
| 2 | 1.64 / 1.63 | +0.0009 | +0.0003 | +0.0006 | +0.0006 |  |
| 3 | 1.60 / 1.61 | +0.0009 | +0.0004 | +0.0006 | +0.0006 (extrapolated) |  |
| 4 | 1.56 / 1.58 | +0.0009 | +0.0004 | +0.0004 | +0.0004 (extrapolated) |  |
| 5 | 1.55 / 1.68 | +0.0006 | -0.0002 | +0.0009 | +0.0010 (extrapolated) |  |

## RL at a large move (A33.2): B @ 1e-4 vs C at B's norm (C between its 3e-5 and 1e-4 finals)

B − C Δ `val_fwe` at B's norm: +0.0123 ± 0.0113 (n 6, 5/6 > 0, one-sided p 0.023; 95% CI [+0.0004, +0.0242]; 2-sd rule not met); without seeds where an arm gained no RL accuracy: +0.0158 ± 0.0084 (n 5, 5/5 > 0, one-sided p 0.007; 95% CI [+0.0054, +0.0261]; 2-sd rule not met).

| seed | ‖Δθ‖ B | C's norms (3e-5, 1e-4) | Δ `val_fwe` B | Δ `val_fwe` C at B's norm | B − C | no RL gain |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 10.32 | 4.16, 10.90 | +0.0366 | +0.0311 | +0.0055 |  |
| 1 | 11.04 | 4.38, 11.33 | +0.0491 | +0.0542 | -0.0051 | C |
| 2 | 11.39 | 4.56, 11.89 | +0.0638 | +0.0377 | +0.0262 |  |
| 3 | 11.49 | 4.22, 11.00 | +0.0542 | +0.0385 (extrapolated) | +0.0158 |  |
| 4 | 11.09 | 4.22, 12.89 | +0.0578 | +0.0363 | +0.0214 |  |
| 5 | 10.84 | 4.32, 11.00 | +0.0444 | +0.0345 | +0.0099 |  |

*Included unchanged from [analysis/phase15/W1.md](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/phase15/W1.md) (generated; do not edit here).*


Runs measured: 86. Δ = after RL − before RL on identical tokens (nats).

| set | arm | RL LR | n | Δ `val_fwe` | Δ `val_mix` | Δ tasks | pass@64 before → after | pass@1 after | KL(π‖π0) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| kl | A | 3e-05 | 3 | +0.0044 ± 0.0002 | +0.0039 ± 0.0002 | -0.0053 ± 0.0015 | 0.824 → 0.973 | +0.774 ± 0.034 | +0.0203 ± 0.0029 |
| kl | B | 1e-05 | 3 | +0.0008 ± 0.0002 | +0.0008 ± 0.0002 | -0.0004 ± 0.0003 | 0.993 → 0.993 | +0.839 ± 0.021 | +0.0016 ± 0.0005 |
| n | A | 3e-06 | 3 | +0.0002 ± 0.0003 | -0.0000 ± 0.0003 | -0.0054 ± 0.0016 | 0.824 → 0.964 | +0.630 ± 0.048 | +0.0151 ± 0.0028 |
| n | A | 1e-05 | 3 | +0.0010 ± 0.0002 | +0.0007 ± 0.0001 | -0.0064 ± 0.0020 | 0.824 → 0.977 | +0.724 ± 0.036 | +0.0181 ± 0.0020 |
| n | A | 3e-05 | 3 | +0.0047 ± 0.0007 | +0.0041 ± 0.0007 | -0.0041 ± 0.0028 | 0.824 → 0.973 | +0.774 ± 0.033 | +0.0209 ± 0.0035 |
| n | B | 3e-06 | 3 | +0.0002 ± 0.0000 | +0.0002 ± 0.0000 | -0.0004 ± 0.0002 | 0.993 → 0.994 | +0.814 ± 0.023 | +0.0011 ± 0.0005 |
| n | B | 1e-05 | 3 | +0.0009 ± 0.0001 | +0.0008 ± 0.0000 | -0.0003 ± 0.0004 | 0.993 → 0.995 | +0.840 ± 0.019 | +0.0017 ± 0.0005 |
| n | B | 3e-05 | 3 | +0.0065 ± 0.0004 | +0.0064 ± 0.0005 | +0.0011 ± 0.0017 | 0.993 → 0.983 | +0.838 ± 0.025 | +0.0028 ± 0.0007 |
| n | Bp | 1e-05 | 3 | +0.0008 ± 0.0001 | +0.0009 ± 0.0001 | -0.0003 ± 0.0002 | 0.995 → 0.994 | +0.829 ± 0.025 | +0.0019 ± 0.0002 |
| n | Bp | 3e-05 | 3 | +0.0056 ± 0.0006 | +0.0053 ± 0.0006 | +0.0011 ± 0.0013 | 0.995 → 0.984 | +0.840 ± 0.020 | +0.0027 ± 0.0008 |
| n | C | 1e-05 | 3 | +0.0009 ± 0.0004 | +0.0006 ± 0.0005 | -0.0053 ± 0.0010 | 0.889 → 0.983 | +0.781 ± 0.014 | +0.0126 ± 0.0024 |
| n | C | 3e-05 | 3 | +0.0047 ± 0.0013 | +0.0041 ± 0.0013 | -0.0035 ± 0.0008 | 0.889 → 0.982 | +0.819 ± 0.015 | +0.0156 ± 0.0017 |
| n | D | 1e-05 | 3 | +0.0005 ± 0.0002 | +0.0003 ± 0.0003 | -0.0011 ± 0.0004 | 0.983 → 0.995 | +0.819 ± 0.020 | +0.0028 ± 0.0007 |
| n | D | 3e-05 | 3 | +0.0030 ± 0.0006 | +0.0028 ± 0.0008 | -0.0009 ± 0.0004 | 0.983 → 0.988 | +0.838 ± 0.012 | +0.0037 ± 0.0010 |
| n | E05 | 1e-05 | 3 | +0.0009 ± 0.0001 | +0.0008 ± 0.0001 | -0.0010 ± 0.0002 | 0.980 → 0.988 | +0.801 ± 0.018 | +0.0041 ± 0.0006 |
| n | E05 | 3e-05 | 3 | +0.0047 ± 0.0009 | +0.0045 ± 0.0008 | -0.0001 ± 0.0012 | 0.980 → 0.979 | +0.831 ± 0.012 | +0.0053 ± 0.0010 |
| n | E10 | 1e-05 | 3 | +0.0009 ± 0.0001 | +0.0008 ± 0.0001 | -0.0003 ± 0.0008 | 0.986 → 0.991 | +0.810 ± 0.021 | +0.0029 ± 0.0004 |
| n | E10 | 3e-05 | 3 | +0.0049 ± 0.0010 | +0.0045 ± 0.0011 | +0.0010 ± 0.0014 | 0.986 → 0.984 | +0.837 ± 0.010 | +0.0044 ± 0.0003 |
| n | E25 | 1e-05 | 3 | +0.0008 ± 0.0001 | +0.0008 ± 0.0001 | -0.0002 ± 0.0006 | 0.985 → 0.992 | +0.825 ± 0.014 | +0.0025 ± 0.0005 |
| n | E25 | 3e-05 | 3 | +0.0046 ± 0.0008 | +0.0043 ± 0.0005 | +0.0010 ± 0.0016 | 0.985 → 0.984 | +0.829 ± 0.008 | +0.0038 ± 0.0010 |
| n | E50 | 1e-05 | 3 | +0.0010 ± 0.0002 | +0.0008 ± 0.0001 | +0.0000 ± 0.0009 | 0.994 → 0.993 | +0.834 ± 0.024 | +0.0023 ± 0.0004 |
| n | E50 | 3e-05 | 3 | +0.0052 ± 0.0010 | +0.0049 ± 0.0006 | +0.0015 ± 0.0022 | 0.994 → 0.988 | +0.851 ± 0.019 | +0.0034 ± 0.0007 |
| n | F | 1e-05 | 2 | +0.0007 ± 0.0001 | +0.0006 ± 0.0001 | -0.0005 ± 0.0002 | 0.994 → 0.993 | +0.836 ± 0.013 | +0.0027 ± 0.0003 |
| n | F | 3e-05 | 1 | +0.0051 | +0.0049 | +0.0007 | 0.992 → 0.988 | +0.833 | +0.0036 |
| s | A | 1e-05 | 1 | — | +0.0006 | -0.0093 | → 0.934 | +0.877 | +0.0553 |
| s | A | 3e-05 | 1 | — | +0.0014 | +0.0068 | → 0.934 | +0.900 | +0.0473 |
| s | B | 1e-05 | 1 | — | +0.0004 | -0.0002 | → 1.000 | +0.982 | +0.0014 |
| s | B | 3e-05 | 1 | — | +0.0006 | +0.0019 | → 0.986 | +0.974 | +0.0014 |
| s | Cx | 1e-05 | 1 | — | +0.0003 | -0.0015 | → 0.996 | +0.980 | +0.0016 |
| s | Cx | 3e-05 | 1 | — | +0.0006 | +0.0013 | → 0.990 | +0.975 | +0.0025 |
| s | Dx | 1e-05 | 1 | — | +0.0003 | -0.0007 | → 0.998 | +0.977 | +0.0011 |
| s | Dx | 3e-05 | 1 | — | +0.0008 | -0.0004 | → 0.992 | +0.979 | +0.0017 |
| x1 | A | 3e-05 | 3 | +0.0037 ± 0.0001 | +0.0033 ± 0.0001 | -0.0068 ± 0.0013 | → 0.870 | +0.488 ± 0.030 | +0.0305 ± 0.0047 |
| x1 | B | 1e-05 | 3 | +0.0009 ± 0.0002 | +0.0008 ± 0.0002 | -0.0007 ± 0.0005 | → 0.973 | +0.637 ± 0.047 | +0.0027 ± 0.0008 |
| x1 | C | 1e-05 | 3 | +0.0009 ± 0.0006 | +0.0005 ± 0.0008 | -0.0062 ± 0.0015 | → 0.913 | +0.522 ± 0.032 | +0.0189 ± 0.0036 |

## G2: FAIL

```
{
 "verdict": "FAIL",
 "below_0.02": {
  "A": true,
  "B": true,
  "C": true,
  "D": true
 },
 "pairs": {
  "A-B": {
   "diff": 0.0037674927175454327,
   "bound": 0.0009890208133892546,
   "within": false
  },
  "A-C": {
   "diff": -2.2296526409467006e-05,
   "bound": 0.002087619893125367,
   "within": true
  },
  "A-D": {
   "diff": 0.001631732715694945,
   "bound": 0.001287093701180646,
   "within": false
  },
  "B-C": {
   "diff": -0.0037897892439548997,
   "bound": 0.0018413139378350176,
   "within": false
  },
  "B-D": {
   "diff": -0.0021357600018504876,
   "bound": 0.0008299942139024975,
   "within": false
  },
  "C-D": {
   "diff": 0.001654029242104412,
   "bound": 0.0020171477496621934,
   "within": true
  }
 },
 "arms": {
  "A": {
   "mean": 0.004677388752738191,
   "sd": 0.0006974743668810367,
   "n": 3
  },
  "B": {
   "mean": 0.0009098960351927587,
   "sd": 5.1093954656773135e-05,
   "n": 3
  },
  "C": {
   "mean": 0.0046996852791476584,
   "sd": 0.0013010026581949327,
   "n": 3
  },
  "D": {
   "mean": 0.0030456560370432464,
   "sd": 0.0005846662341484619,
   "n": 3
  }
 }
}
```
