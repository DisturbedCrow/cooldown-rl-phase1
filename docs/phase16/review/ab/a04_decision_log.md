# 4. Decision log: R11 and R11-k16, every application verbatim

*25 entries of [results/phase16/decisions.jsonl](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/results/phase16/decisions.jsonl) (written by [analysis/phase16/decide16.py](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/phase16/decide16.py)); floats rounded to 5 significant digits here. R14 (lane arbitration) entries are in the Paper C pack.*

## 1. 2026-12-31 06:31 — R11

**Outcome:** healthy

**Inputs:**

```json
{"run": "rl-p16-k-n-s0-A-lr3e-5-k2", "rule": "entropy mean 251-300 < 0.005 and pass1(300) < pass1(0) - 0.10, or a non-finite/skipped step"}
```

**Result:**

```json
{
 "run": "rl-p16-k-n-s0-A-lr3e-5-k2",
 "entropy_mean_251_300": 0.011156,
 "pass1_step0": 0.22852,
 "pass1_step300": 0.81006,
 "clause_entropy_below_0.005": false,
 "clause_pass1_drop_over_0.10": false,
 "nonfinite_or_skipped_steps": [],
 "n_nonfinite_or_skipped": 0,
 "collapsed": false
}
```

*Runs:* `rl-p16-k-n-s0-A-lr3e-5-k2`

## 2. 2026-12-31 06:52 — R11

**Outcome:** healthy

**Inputs:**

```json
{"run": "rl-p16-k-n-s0-B-lr3e-5-k2", "rule": "entropy mean 251-300 < 0.005 and pass1(300) < pass1(0) - 0.10, or a non-finite/skipped step"}
```

**Result:**

```json
{
 "run": "rl-p16-k-n-s0-B-lr3e-5-k2",
 "entropy_mean_251_300": 0.0080272,
 "pass1_step0": 0.71216,
 "pass1_step300": 0.84033,
 "clause_entropy_below_0.005": false,
 "clause_pass1_drop_over_0.10": false,
 "nonfinite_or_skipped_steps": [],
 "n_nonfinite_or_skipped": 0,
 "collapsed": false
}
```

*Runs:* `rl-p16-k-n-s0-B-lr3e-5-k2`

## 3. 2026-12-31 06:52 — R11

**Outcome:** healthy

**Inputs:**

```json
{"run": "rl-p16-k-n-s1-A-lr3e-5-k2", "rule": "entropy mean 251-300 < 0.005 and pass1(300) < pass1(0) - 0.10, or a non-finite/skipped step"}
```

**Result:**

```json
{
 "run": "rl-p16-k-n-s1-A-lr3e-5-k2",
 "entropy_mean_251_300": 0.01588,
 "pass1_step0": 0.21582,
 "pass1_step300": 0.82495,
 "clause_entropy_below_0.005": false,
 "clause_pass1_drop_over_0.10": false,
 "nonfinite_or_skipped_steps": [],
 "n_nonfinite_or_skipped": 0,
 "collapsed": false
}
```

*Runs:* `rl-p16-k-n-s1-A-lr3e-5-k2`

## 4. 2026-12-31 06:52 — R11

**Outcome:** healthy

**Inputs:**

```json
{"run": "rl-p16-k-n-s1-B-lr3e-5-k2", "rule": "entropy mean 251-300 < 0.005 and pass1(300) < pass1(0) - 0.10, or a non-finite/skipped step"}
```

**Result:**

```json
{
 "run": "rl-p16-k-n-s1-B-lr3e-5-k2",
 "entropy_mean_251_300": 0.012726,
 "pass1_step0": 0.76465,
 "pass1_step300": 0.8623,
 "clause_entropy_below_0.005": false,
 "clause_pass1_drop_over_0.10": false,
 "nonfinite_or_skipped_steps": [],
 "n_nonfinite_or_skipped": 0,
 "collapsed": false
}
```

*Runs:* `rl-p16-k-n-s1-B-lr3e-5-k2`

## 5. 2026-12-31 08:18 — R11

**Outcome:** healthy

**Inputs:**

```json
{"run": "rl-p16-k-n-s2-A-lr3e-5-k2", "rule": "entropy mean 251-300 < 0.005 and pass1(300) < pass1(0) - 0.10, or a non-finite/skipped step"}
```

**Result:**

```json
{
 "run": "rl-p16-k-n-s2-A-lr3e-5-k2",
 "entropy_mean_251_300": 0.016379,
 "pass1_step0": 0.19238,
 "pass1_step300": 0.77319,
 "clause_entropy_below_0.005": false,
 "clause_pass1_drop_over_0.10": false,
 "nonfinite_or_skipped_steps": [],
 "n_nonfinite_or_skipped": 0,
 "collapsed": false
}
```

*Runs:* `rl-p16-k-n-s2-A-lr3e-5-k2`

## 6. 2026-12-31 08:18 — R11

**Outcome:** healthy

**Inputs:**

```json
{"run": "rl-p16-k-n-s2-B-lr3e-5-k2", "rule": "entropy mean 251-300 < 0.005 and pass1(300) < pass1(0) - 0.10, or a non-finite/skipped step"}
```

**Result:**

```json
{
 "run": "rl-p16-k-n-s2-B-lr3e-5-k2",
 "entropy_mean_251_300": 0.014994,
 "pass1_step0": 0.69556,
 "pass1_step300": 0.84473,
 "clause_entropy_below_0.005": false,
 "clause_pass1_drop_over_0.10": false,
 "nonfinite_or_skipped_steps": [],
 "n_nonfinite_or_skipped": 0,
 "collapsed": false
}
```

*Runs:* `rl-p16-k-n-s2-B-lr3e-5-k2`

## 7. 2026-12-31 10:59 — R11

**Outcome:** healthy

**Inputs:**

```json
{"run": "rl-p16-k-n-s0-A-lr3e-5-k8", "rule": "entropy mean 251-300 < 0.005 and pass1(300) < pass1(0) - 0.10, or a non-finite/skipped step"}
```

**Result:**

```json
{
 "run": "rl-p16-k-n-s0-A-lr3e-5-k8",
 "entropy_mean_251_300": 0.071421,
 "pass1_step0": 0.22852,
 "pass1_step300": 0.68628,
 "clause_entropy_below_0.005": false,
 "clause_pass1_drop_over_0.10": false,
 "nonfinite_or_skipped_steps": [],
 "n_nonfinite_or_skipped": 0,
 "collapsed": false
}
```

*Runs:* `rl-p16-k-n-s0-A-lr3e-5-k8`

## 8. 2026-12-31 10:59 — R11

**Outcome:** healthy

**Inputs:**

```json
{"run": "rl-p16-k-n-s0-B-lr3e-5-k8", "rule": "entropy mean 251-300 < 0.005 and pass1(300) < pass1(0) - 0.10, or a non-finite/skipped step"}
```

**Result:**

```json
{
 "run": "rl-p16-k-n-s0-B-lr3e-5-k8",
 "entropy_mean_251_300": 0.025786,
 "pass1_step0": 0.71216,
 "pass1_step300": 0.73853,
 "clause_entropy_below_0.005": false,
 "clause_pass1_drop_over_0.10": false,
 "nonfinite_or_skipped_steps": [],
 "n_nonfinite_or_skipped": 0,
 "collapsed": false
}
```

*Runs:* `rl-p16-k-n-s0-B-lr3e-5-k8`

## 9. 2026-12-31 12:19 — R11

**Outcome:** healthy

**Inputs:**

```json
{"run": "rl-p16-k-n-s1-A-lr3e-5-k8", "rule": "entropy mean 251-300 < 0.005 and pass1(300) < pass1(0) - 0.10, or a non-finite/skipped step"}
```

**Result:**

```json
{
 "run": "rl-p16-k-n-s1-A-lr3e-5-k8",
 "entropy_mean_251_300": 0.052723,
 "pass1_step0": 0.21582,
 "pass1_step300": 0.76831,
 "clause_entropy_below_0.005": false,
 "clause_pass1_drop_over_0.10": false,
 "nonfinite_or_skipped_steps": [],
 "n_nonfinite_or_skipped": 0,
 "collapsed": false
}
```

*Runs:* `rl-p16-k-n-s1-A-lr3e-5-k8`

## 10. 2026-12-31 13:04 — R11

**Outcome:** healthy

**Inputs:**

```json
{"run": "rl-p16-k-n-s1-B-lr3e-5-k8", "rule": "entropy mean 251-300 < 0.005 and pass1(300) < pass1(0) - 0.10, or a non-finite/skipped step"}
```

**Result:**

```json
{
 "run": "rl-p16-k-n-s1-B-lr3e-5-k8",
 "entropy_mean_251_300": 0.59127,
 "pass1_step0": 0.76465,
 "pass1_step300": 0.86328,
 "clause_entropy_below_0.005": false,
 "clause_pass1_drop_over_0.10": false,
 "nonfinite_or_skipped_steps": [],
 "n_nonfinite_or_skipped": 0,
 "collapsed": false
}
```

*Runs:* `rl-p16-k-n-s1-B-lr3e-5-k8`

## 11. 2026-12-31 13:26 — R11

**Outcome:** healthy

**Inputs:**

```json
{"run": "rl-p16-k-n-s0-A-lr3e-5-k4-negzero", "rule": "entropy mean 251-300 < 0.005 and pass1(300) < pass1(0) - 0.10, or a non-finite/skipped step"}
```

**Result:**

```json
{
 "run": "rl-p16-k-n-s0-A-lr3e-5-k4-negzero",
 "entropy_mean_251_300": 0.0091928,
 "pass1_step0": 0.22852,
 "pass1_step300": 0.8252,
 "clause_entropy_below_0.005": false,
 "clause_pass1_drop_over_0.10": false,
 "nonfinite_or_skipped_steps": [],
 "n_nonfinite_or_skipped": 0,
 "collapsed": false
}
```

*Runs:* `rl-p16-k-n-s0-A-lr3e-5-k4-negzero`

## 12. 2026-12-31 13:26 — R11

**Outcome:** healthy

**Inputs:**

```json
{"run": "rl-p16-k-n-s0-B-lr3e-5-k4-negzero", "rule": "entropy mean 251-300 < 0.005 and pass1(300) < pass1(0) - 0.10, or a non-finite/skipped step"}
```

**Result:**

```json
{
 "run": "rl-p16-k-n-s0-B-lr3e-5-k4-negzero",
 "entropy_mean_251_300": 0.0077252,
 "pass1_step0": 0.71216,
 "pass1_step300": 0.79297,
 "clause_entropy_below_0.005": false,
 "clause_pass1_drop_over_0.10": false,
 "nonfinite_or_skipped_steps": [],
 "n_nonfinite_or_skipped": 0,
 "collapsed": false
}
```

*Runs:* `rl-p16-k-n-s0-B-lr3e-5-k4-negzero`

## 13. 2026-12-31 15:34 — R11

**Outcome:** healthy

**Inputs:**

```json
{"run": "rl-p16-k-n-s1-A-lr3e-5-k4-negzero", "rule": "entropy mean 251-300 < 0.005 and pass1(300) < pass1(0) - 0.10, or a non-finite/skipped step"}
```

**Result:**

```json
{
 "run": "rl-p16-k-n-s1-A-lr3e-5-k4-negzero",
 "entropy_mean_251_300": 0.012831,
 "pass1_step0": 0.21582,
 "pass1_step300": 0.78027,
 "clause_entropy_below_0.005": false,
 "clause_pass1_drop_over_0.10": false,
 "nonfinite_or_skipped_steps": [],
 "n_nonfinite_or_skipped": 0,
 "collapsed": false
}
```

*Runs:* `rl-p16-k-n-s1-A-lr3e-5-k4-negzero`

## 14. 2026-12-31 15:34 — R11

**Outcome:** healthy

**Inputs:**

```json
{"run": "rl-p16-k-n-s1-B-lr3e-5-k4-negzero", "rule": "entropy mean 251-300 < 0.005 and pass1(300) < pass1(0) - 0.10, or a non-finite/skipped step"}
```

**Result:**

```json
{
 "run": "rl-p16-k-n-s1-B-lr3e-5-k4-negzero",
 "entropy_mean_251_300": 0.011165,
 "pass1_step0": 0.76465,
 "pass1_step300": 0.83887,
 "clause_entropy_below_0.005": false,
 "clause_pass1_drop_over_0.10": false,
 "nonfinite_or_skipped_steps": [],
 "n_nonfinite_or_skipped": 0,
 "collapsed": false
}
```

*Runs:* `rl-p16-k-n-s1-B-lr3e-5-k4-negzero`

## 15. 2026-12-31 15:55 — R11

**Outcome:** healthy

**Inputs:**

```json
{"run": "rl-p16-k-n-s2-B-lr3e-5-k4-negzero", "rule": "entropy mean 251-300 < 0.005 and pass1(300) < pass1(0) - 0.10, or a non-finite/skipped step"}
```

**Result:**

```json
{
 "run": "rl-p16-k-n-s2-B-lr3e-5-k4-negzero",
 "entropy_mean_251_300": 0.01296,
 "pass1_step0": 0.69556,
 "pass1_step300": 0.8125,
 "clause_entropy_below_0.005": false,
 "clause_pass1_drop_over_0.10": false,
 "nonfinite_or_skipped_steps": [],
 "n_nonfinite_or_skipped": 0,
 "collapsed": false
}
```

*Runs:* `rl-p16-k-n-s2-B-lr3e-5-k4-negzero`

## 16. 2026-12-31 16:16 — R11

**Outcome:** healthy

**Inputs:**

```json
{"run": "rl-p16-k-n-s2-A-lr3e-5-k4-negzero", "rule": "entropy mean 251-300 < 0.005 and pass1(300) < pass1(0) - 0.10, or a non-finite/skipped step"}
```

**Result:**

```json
{
 "run": "rl-p16-k-n-s2-A-lr3e-5-k4-negzero",
 "entropy_mean_251_300": 0.013291,
 "pass1_step0": 0.19238,
 "pass1_step300": 0.81543,
 "clause_entropy_below_0.005": false,
 "clause_pass1_drop_over_0.10": false,
 "nonfinite_or_skipped_steps": [],
 "n_nonfinite_or_skipped": 0,
 "collapsed": false
}
```

*Runs:* `rl-p16-k-n-s2-A-lr3e-5-k4-negzero`

## 17. 2026-12-31 17:18 — R11

**Outcome:** healthy

**Inputs:**

```json
{"run": "rl-p16-k-n-s2-B-lr3e-5-k8", "rule": "entropy mean 251-300 < 0.005 and pass1(300) < pass1(0) - 0.10, or a non-finite/skipped step"}
```

**Result:**

```json
{
 "run": "rl-p16-k-n-s2-B-lr3e-5-k8",
 "entropy_mean_251_300": 0.26448,
 "pass1_step0": 0.69482,
 "pass1_step300": 0.70093,
 "clause_entropy_below_0.005": false,
 "clause_pass1_drop_over_0.10": false,
 "nonfinite_or_skipped_steps": [],
 "n_nonfinite_or_skipped": 0,
 "collapsed": false
}
```

*Runs:* `rl-p16-k-n-s2-B-lr3e-5-k8`

## 18. 2026-12-31 17:38 — R11

**Outcome:** healthy

**Inputs:**

```json
{"run": "rl-p16-k-n-s2-A-lr3e-5-k8", "rule": "entropy mean 251-300 < 0.005 and pass1(300) < pass1(0) - 0.10, or a non-finite/skipped step"}
```

**Result:**

```json
{
 "run": "rl-p16-k-n-s2-A-lr3e-5-k8",
 "entropy_mean_251_300": 0.070799,
 "pass1_step0": 0.19214,
 "pass1_step300": 0.72485,
 "clause_entropy_below_0.005": false,
 "clause_pass1_drop_over_0.10": false,
 "nonfinite_or_skipped_steps": [],
 "n_nonfinite_or_skipped": 0,
 "collapsed": false
}
```

*Runs:* `rl-p16-k-n-s2-A-lr3e-5-k8`

## 19. 2026-12-31 17:38 — R11-k16

**Outcome:** {"A": {"`k8_collapsed_seeds`": 0, "outcome": "add k = 16"}, "B": {"`k8_collapsed_seeds`": 0, "outcome": "add k = 16"}}

**Inputs:**

```json
{"k8_runs": ["rl-p16-k-n-s0-A-lr3e-5-k8", "rl-p16-k-n-s1-A-lr3e-5-k8", "rl-p16-k-n-s2-A-lr3e-5-k8", "rl-p16-k-n-s0-B-lr3e-5-k8", "rl-p16-k-n-s1-B-lr3e-5-k8", "rl-p16-k-n-s2-B-lr3e-5-k8"]}
```

**Result:**

```json
{
 "A": {
  "k8_collapsed_seeds": 0,
  "outcome": "add k = 16"
 },
 "B": {
  "k8_collapsed_seeds": 0,
  "outcome": "add k = 16"
 }
}
```

*Runs:* `rl-p16-k-n-s0-A-lr3e-5-k16`, `rl-p16-k-n-s1-A-lr3e-5-k16`, `rl-p16-k-n-s2-A-lr3e-5-k16`, `rl-p16-k-n-s0-B-lr3e-5-k16`, `rl-p16-k-n-s1-B-lr3e-5-k16`, `rl-p16-k-n-s2-B-lr3e-5-k16`

## 20. 2027-01-01 01:13 — R11

**Outcome:** healthy

**Inputs:**

```json
{"run": "rl-p16-k-n-s0-A-lr3e-5-k16", "rule": "entropy mean 251-300 < 0.005 and pass1(300) < pass1(0) - 0.10, or a non-finite/skipped step"}
```

**Result:**

```json
{
 "run": "rl-p16-k-n-s0-A-lr3e-5-k16",
 "entropy_mean_251_300": 2.0775,
 "pass1_step0": 0.22852,
 "pass1_step300": 0.6958,
 "clause_entropy_below_0.005": false,
 "clause_pass1_drop_over_0.10": false,
 "nonfinite_or_skipped_steps": [],
 "n_nonfinite_or_skipped": 0,
 "collapsed": false
}
```

*Runs:* `rl-p16-k-n-s0-A-lr3e-5-k16`

## 21. 2027-01-01 05:02 — R11

**Outcome:** healthy

**Inputs:**

```json
{"run": "rl-p16-k-n-s0-B-lr3e-5-k16", "rule": "entropy mean 251-300 < 0.005 and pass1(300) < pass1(0) - 0.10, or a non-finite/skipped step"}
```

**Result:**

```json
{
 "run": "rl-p16-k-n-s0-B-lr3e-5-k16",
 "entropy_mean_251_300": 0.60295,
 "pass1_step0": 0.71216,
 "pass1_step300": 0.74341,
 "clause_entropy_below_0.005": false,
 "clause_pass1_drop_over_0.10": false,
 "nonfinite_or_skipped_steps": [],
 "n_nonfinite_or_skipped": 0,
 "collapsed": false
}
```

*Runs:* `rl-p16-k-n-s0-B-lr3e-5-k16`

## 22. 2027-01-01 05:02 — R11

**Outcome:** healthy

**Inputs:**

```json
{"run": "rl-p16-k-n-s1-B-lr3e-5-k16", "rule": "entropy mean 251-300 < 0.005 and pass1(300) < pass1(0) - 0.10, or a non-finite/skipped step"}
```

**Result:**

```json
{
 "run": "rl-p16-k-n-s1-B-lr3e-5-k16",
 "entropy_mean_251_300": 0.88696,
 "pass1_step0": 0.76465,
 "pass1_step300": 0.79834,
 "clause_entropy_below_0.005": false,
 "clause_pass1_drop_over_0.10": false,
 "nonfinite_or_skipped_steps": [],
 "n_nonfinite_or_skipped": 0,
 "collapsed": false
}
```

*Runs:* `rl-p16-k-n-s1-B-lr3e-5-k16`

## 23. 2027-01-01 06:24 — R11

**Outcome:** healthy

**Inputs:**

```json
{"run": "rl-p16-k-n-s2-B-lr3e-5-k16", "rule": "entropy mean 251-300 < 0.005 and pass1(300) < pass1(0) - 0.10, or a non-finite/skipped step"}
```

**Result:**

```json
{
 "run": "rl-p16-k-n-s2-B-lr3e-5-k16",
 "entropy_mean_251_300": 1.6386,
 "pass1_step0": 0.69556,
 "pass1_step300": 0.69092,
 "clause_entropy_below_0.005": false,
 "clause_pass1_drop_over_0.10": false,
 "nonfinite_or_skipped_steps": [],
 "n_nonfinite_or_skipped": 0,
 "collapsed": false
}
```

*Runs:* `rl-p16-k-n-s2-B-lr3e-5-k16`

## 24. 2027-01-01 07:05 — R11

**Outcome:** healthy

**Inputs:**

```json
{"run": "rl-p16-k-n-s2-A-lr3e-5-k16", "rule": "entropy mean 251-300 < 0.005 and pass1(300) < pass1(0) - 0.10, or a non-finite/skipped step"}
```

**Result:**

```json
{
 "run": "rl-p16-k-n-s2-A-lr3e-5-k16",
 "entropy_mean_251_300": 1.0818,
 "pass1_step0": 0.19263,
 "pass1_step300": 0.54517,
 "clause_entropy_below_0.005": false,
 "clause_pass1_drop_over_0.10": false,
 "nonfinite_or_skipped_steps": [],
 "n_nonfinite_or_skipped": 0,
 "collapsed": false
}
```

*Runs:* `rl-p16-k-n-s2-A-lr3e-5-k16`

## 25. 2027-01-01 09:28 — R11

**Outcome:** healthy

**Inputs:**

```json
{"run": "rl-p16-k-n-s1-A-lr3e-5-k16", "rule": "entropy mean 251-300 < 0.005 and pass1(300) < pass1(0) - 0.10, or a non-finite/skipped step"}
```

**Result:**

```json
{
 "run": "rl-p16-k-n-s1-A-lr3e-5-k16",
 "entropy_mean_251_300": 1.379,
 "pass1_step0": 0.21655,
 "pass1_step300": 0.77271,
 "clause_entropy_below_0.005": false,
 "clause_pass1_drop_over_0.10": false,
 "nonfinite_or_skipped_steps": [],
 "n_nonfinite_or_skipped": 0,
 "collapsed": false
}
```

*Runs:* `rl-p16-k-n-s1-A-lr3e-5-k16`
