# 4b. Decision log (2026-12-30): every rule application, verbatim

*Each entry of [results/phase15/decisions.jsonl](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/results/phase15/decisions.jsonl) (written by the script that applied the rule), in order; floats rounded to 5 significant digits here, full precision in the file. Entries 24–36 of 36.*

## 24. 2026-12-30 00:53 — W5 (A5.5)

**Outcome:** prediction does not hold (fails on seed(s) 0, 1, 2)

**Inputs** (runs and parameters):

```json
{"seeds": [0, 1, 2], "arms": {"A": "3e-5", "B": "1e-5"}}
```

**Result:**

```json
{
 "seeds": {
  "0": {
   "points": {
    "A_k1": {
     "run": "results/stage4/sweep/rl-n-s0-A-lr3e-5",
     "loss": "results/phase15/w1/p15-w1-part2/rl-n-s0-A-lr3e-5/loss.json",
     "pass1_300": 0.78613,
     "d_val_fwe": 0.0044764
    },
    "A_k4": {
     "run": "results/phase15/w5/rl-p15-w5-n-s0-A-lr3e-5-k4",
     "loss": "results/phase15/w5/rl-p15-w5-n-s0-A-lr3e-5-k4/loss.json",
     "pass1_300": 0.80688,
     "d_val_fwe": 0.14769
    },
    "B_k1": {
     "run": "results/stage4/sweep/rl-n-s0-B-lr1e-5",
     "loss": "results/phase15/w1/p15-w1-part1/rl-n-s0-B-lr1e-5/loss.json",
     "pass1_300": 0.84937,
     "d_val_fwe": 0.00096155
    },
    "B_k4": {
     "run": "results/phase15/w5/rl-p15-w5-n-s0-B-lr1e-5-k4",
     "loss": "results/phase15/w5/rl-p15-w5-n-s0-B-lr1e-5-k4/loss.json",
     "pass1_300": 0.85693,
     "d_val_fwe": 0.01067
    }
   },
   "complete": true,
   "B_forgetting_change": 0.0097081,
   "A_forgetting_change": 0.14322,
   "gap_k1": 0.063232,
   "gap_k4": 0.050049,
   "holds": false
  },
  "1": {
   "points": {
    "A_k1": {
     "run": "results/stage4/sweep/rl-n-s1-A-lr3e-5",
     "loss": "results/phase15/w1/p15-w1-part1/rl-n-s1-A-lr3e-5/loss.json",
     "pass1_300": 0.7998,
     "d_val_fwe": 0.0041025
    },
    "A_k4": {
     "run": "results/phase15/w5/rl-p15-w5-n-s1-A-lr3e-5-k4",
     "loss": "results/phase15/w5/rl-p15-w5-n-s1-A-lr3e-5-k4/loss.json",
     "pass1_300": 0.823,
     "d_val_fwe": 0.16018
    },
    "B_k1": {
     "run": "results/stage4/sweep/rl-n-s1-B-lr1e-5",
     "loss": "results/phase15/w1/p15-w1-part0/rl-n-s1-B-lr1e-5/loss.json",
     "pass1_300": 0.85376,
     "d_val_fwe": 0.00085938
    },
    "B_k4": {
     "run": "results/phase15/w5/rl-p15-w5-n-s1-B-lr1e-5-k4",
     "loss": "results/phase15/w5/rl-p15-w5-n-s1-B-lr1e-5-k4/loss.json",
     "pass1_300": 0.86841,
     "d_val_fwe": 0.016072
    }
   },
   "complete": true,
   "B_forgetting_change": 0.015212,
   "A_forgetting_change": 0.15607,
   "gap_k1": 0.053955,
   "gap_k4": 0.04541,
   "holds": false
  },
  "2": {
   "points": {
    "A_k1": {
     "run": "results/stage4/sweep/rl-n-s2-A-lr3e-5",
     "loss": "results/phase15/w1/p15-w1-part2/rl-n-s2-A-lr3e-5/loss.json",
     "pass1_300": 0.74194,
     "d_val_fwe": 0.0054533
    },
    "A_k4": {
     "run": "results/phase15/w5/rl-p15-w5-n-s2-A-lr3e-5-k4",
     "loss": "results/phase15/w5/rl-p15-w5-n-s2-A-lr3e-5-k4/loss.json",
     "pass1_300": 0.74927,
     "d_val_fwe": 0.1357
    },
    "B_k1": {
     "run": "results/stage4/sweep/rl-n-s2-B-lr1e-5",
     "loss": "results/phase15/w1/p15-w1-part1/rl-n-s2-B-lr1e-5/loss.json",
     "pass1_300": 0.8269,
     "d_val_fwe": 0.00090876
    },
    "B_k4": {
     "run": "results/phase15/w5/rl-p15-w5-n-s2-B-lr1e-5-k4",
     "loss": "results/phase15/w5/rl-p15-w5-n-s2-B-lr1e-5-k4/loss.json",
     "pass1_300": 0.8562,
     "d_val_fwe": 0.013908
    }
   },
   "complete": true,
   "B_forgetting_change": 0.013,
   "A_forgetting_change": 0.13024,
   "gap_k1": 0.084961,
   "gap_k4": 0.10693,
   "holds": false
  }
 },
 "outcome": "prediction does not hold (fails on seed(s) 0, 1, 2)"
}
```

## 25. 2026-12-30 02:08 — R5 (C-B)

**Outcome:** equivalent

**Inputs** (runs and parameters):

```json
{"step": 1500, "seeds": [0, 1, 2, 3, 4, 5]}
```

**Result:**

```json
{
 "seeds": [
  0,
  1,
  2,
  3,
  4,
  5
 ],
 "runs_x": [
  "/home/vivek/Desktop/cooldown-rl-phase1/results/phase15/w3c/rl-p15-w3c-n-s0-C-lr3e-5",
  "/home/vivek/Desktop/cooldown-rl-phase1/results/phase15/w3c/rl-p15-w3c-n-s1-C-lr3e-5",
  "/home/vivek/Desktop/cooldown-rl-phase1/results/phase15/w3c/rl-p15-w3c-n-s2-C-lr3e-5",
  "/home/vivek/Desktop/cooldown-rl-phase1/results/phase15/w6/rl-p15-w6-n-s3-C-lr3e-5",
  "/home/vivek/Desktop/cooldown-rl-phase1/results/phase15/w6/rl-p15-w6-n-s4-C-lr3e-5",
  "/home/vivek/Desktop/cooldown-rl-phase1/results/phase15/w6/rl-p15-w6-n-s5-C-lr3e-5"
 ],
 "runs_b": [
  "/home/vivek/Desktop/cooldown-rl-phase1/results/phase15/w3c/rl-p15-w3c-n-s0-B-lr1e-5",
  "/home/vivek/Desktop/cooldown-rl-phase1/results/phase15/w3c/rl-p15-w3c-n-s1-B-lr1e-5",
  "/home/vivek/Desktop/cooldown-rl-phase1/results/phase15/w3c/rl-p15-w3c-n-s2-B-lr1e-5",
  "/home/vivek/Desktop/cooldown-rl-phase1/results/phase15/w6/rl-p15-w6-n-s3-B-lr1e-5",
  "/home/vivek/Desktop/cooldown-rl-phase1/results/phase15/w6/rl-p15-w6-n-s4-B-lr1e-5",
  "/home/vivek/Desktop/cooldown-rl-phase1/results/phase15/w6/rl-p15-w6-n-s5-B-lr1e-5"
 ],
 "step": 1500,
 "per_seed": [
  -0.0061035,
  0.012451,
  0.011963,
  0.026367,
  0.0090332,
  -0.0036621
 ],
 "n": 6,
 "mean": 0.0083415,
 "sd": 0.011901,
 "ci90": [
  -0.0014484,
  0.018131
 ],
 "margin": 0.02,
 "outcome": "equivalent"
}
```

## 26. 2026-12-30 02:08 — R5 (D-B)

**Outcome:** equivalent

**Inputs** (runs and parameters):

```json
{"step": 300, "seeds": [0, 1, 2, 3, 4, 5]}
```

**Result:**

```json
{
 "seeds": [
  0,
  1,
  2,
  3,
  4,
  5
 ],
 "runs_x": [
  "/home/vivek/Desktop/cooldown-rl-phase1/results/stage4/wave2/rl-n-s0-D-lr3e-5",
  "/home/vivek/Desktop/cooldown-rl-phase1/results/stage4/wave2/rl-n-s1-D-lr3e-5",
  "/home/vivek/Desktop/cooldown-rl-phase1/results/stage4/wave2/rl-n-s2-D-lr3e-5",
  "/home/vivek/Desktop/cooldown-rl-phase1/results/phase15/w6/rl-p15-w6-n-s3-D-lr3e-5",
  "/home/vivek/Desktop/cooldown-rl-phase1/results/phase15/w6/rl-p15-w6-n-s4-D-lr3e-5",
  "/home/vivek/Desktop/cooldown-rl-phase1/results/phase15/w6/rl-p15-w6-n-s5-D-lr3e-5"
 ],
 "runs_b": [
  "/home/vivek/Desktop/cooldown-rl-phase1/results/phase15/w3c/rl-p15-w3c-n-s0-B-lr1e-5",
  "/home/vivek/Desktop/cooldown-rl-phase1/results/phase15/w3c/rl-p15-w3c-n-s1-B-lr1e-5",
  "/home/vivek/Desktop/cooldown-rl-phase1/results/phase15/w3c/rl-p15-w3c-n-s2-B-lr1e-5",
  "/home/vivek/Desktop/cooldown-rl-phase1/results/phase15/w6/rl-p15-w6-n-s3-B-lr1e-5",
  "/home/vivek/Desktop/cooldown-rl-phase1/results/phase15/w6/rl-p15-w6-n-s4-B-lr1e-5",
  "/home/vivek/Desktop/cooldown-rl-phase1/results/phase15/w6/rl-p15-w6-n-s5-B-lr1e-5"
 ],
 "step": 300,
 "per_seed": [
  -0.016357,
  -0.00097656,
  0.013184,
  -0.0041504,
  -0.001709,
  -0.016113
 ],
 "n": 6,
 "mean": -0.0043538,
 "sd": 0.011031,
 "ci90": [
  -0.013428,
  0.0047202
 ],
 "margin": 0.02,
 "outcome": "equivalent"
}
```

## 27. 2026-12-30 09:19 — A30 same-direction probe (exploratory)

**Inputs** (runs and parameters):

```json
{"runs": "RL 3e-5 finals of B, C x seeds 0-2"}
```

**Result:**

```json
{
 "reading": "mixed",
 "summary": "mixed (A30's reading, 3 seeds): R = ΔL(B + t·dC) / ΔL(C + t·dB) at t = 1: 1.28, 1.19, 1.93; t = 2: 1.30, 1.38, 1.82; random direction: 1.03, 0.73, -3.72.",
 "R": {
  "0": {
   "0.5": 1.2474,
   "1": 1.2757,
   "2": 1.3029
  },
  "1": {
   "0.5": 0.94194,
   "1": 1.1931,
   "2": 1.3811
  },
  "2": {
   "0.5": 2.3432,
   "1": 1.9336,
   "2": 1.8202
  }
 }
}
```

## 28. 2026-12-30 09:19 — A28/A29 robustness of the forgetting claims (exploratory)

**Inputs** (runs and parameters):

```json
{"runs": "SFT w2, w2x, w2y; RL W1, W1b"}
```

**Result:**

```json
{
 "sft": {
  "3e-5": {
   "matched_norm": {
    "n": 6,
    "diffs": [
     0.0010304,
     0.0005777,
     0.00077834,
     0.0013133,
     0.00070525,
     0.0019055
    ],
    "mean": 0.0010518,
    "sd": 0.00049341,
    "t": 5.2213,
    "p_one_sided": 0.0017031,
    "ci95": [
     0.00053387,
     0.0015697
    ],
    "positive": 6,
    "exceeds_2sd": true,
    "p_holm": 0.0017031
   },
   "matched_steps": {
    "n": 6,
    "diffs": [
     0.00041794,
     -7.3162e-05,
     -0.00026375,
     0.00047848,
     0.00017272,
     0.0013672
    ],
    "mean": 0.00034991,
    "sd": 0.00057324,
    "t": 1.4952,
    "p_one_sided": 0.097555,
    "ci95": [
     -0.00025177,
     0.00095158
    ],
    "positive": 4,
    "exceeds_2sd": false
   },
   "matched_acc": {
    "n": 6,
    "diffs": [
     -0.00079389,
     -0.0010966,
     -0.00089541,
     -0.00057367,
     -0.00020724,
     0.00021268
    ],
    "mean": -0.00055902,
    "sd": 0.00048514,
    "t": -2.8225,
    "p_one_sided": 0.9815,
    "ci95": [
     -0.0010682,
     -4.9819e-05
    ],
    "positive": 1,
    "exceeds_2sd": false
   },
   "reading": "B forgets more than C per unit move (n = 6)"
  },
  "1e-4": {
   "matched_norm": {
    "n": 6,
    "diffs": [
     0.005001,
     0.0058542,
     0.0045716,
     0.0064389,
     0.004766,
     0.0057492
    ],
    "mean": 0.0053968,
    "sd": 0.00072867,
    "t": 18.142,
    "p_one_sided": 4.6755e-06,
    "ci95": [
     0.004632,
     0.0061616
    ],
    "positive": 6,
    "exceeds_2sd": true,
    "p_holm": 1.4026e-05
   },
   "matched_steps": {
    "n": 6,
    "diffs": [
     0.0025941,
     0.0042441,
     0.0013054,
     0.0031339,
     0.0032605,
     0.0037642
    ],
    "mean": 0.0030504,
    "sd": 0.0010236,
    "t": 7.2995,
    "p_one_sided": 0.00037776,
    "ci95": [
     0.001976,
     0.0041247
    ],
    "positive": 6,
    "exceeds_2sd": true
   },
   "matched_acc": {
    "n": 6,
    "diffs": [
     0.0023555,
     -0.0019752,
     0.00030189,
     0.0016363,
     0.0026668,
     0.004648
    ],
    "mean": 0.0016055,
    "sd": 0.0022569,
    "t": 1.7426,
    "p_one_sided": 0.070936,
    "ci95": [
     -0.00076327,
     0.0039744
    ],
    "positive": 5,
    "exceeds_2sd": false
   },
   "reading": "B forgets more than C per unit move (n = 6)"
  },
  "2e-4": {
   "matched_norm": {
    "n": 3,
    "diffs": [
     0.0071649,
     0.011709,
     0.0057776
    ],
    "mean": 0.008217,
    "sd": 0.0031023,
    "t": 4.5877,
    "p_one_sided": 0.022187,
    "ci95": [
     0.00050992,
     0.015924
    ],
    "positive": 3,
    "exceeds_2sd": true
   },
   "matched_steps": {
    "n": 3,
    "diffs": [
     0.0039853,
     0.0095542,
     -0.0023646
    ],
    "mean": 0.0037249,
    "sd": 0.0059637,
    "t": 1.0818,
    "p_one_sided": 0.19621,
    "ci95": [
     -0.011091,
     0.018541
    ],
    "positive": 2,
    "exceeds_2sd": false
   },
   "matched_acc": {
    "n": 3,
    "diffs": [
     -0.0022682,
     0.0052668,
     -0.0063565
    ],
    "mean": -0.0011193,
    "sd": 0.0058962,
    "t": -0.3288,
    "p_one_sided": 0.61323,
    "ci95": [
     -0.015767,
     0.013529
    ],
    "positive": 1,
    "exceeds_2sd": false
   },
   "reading": null
  },
  "3e-4": {
   "matched_norm": {
    "n": 6,
    "diffs": [
     0.0083392,
     0.02306,
     0.016928,
     0.020673,
     0.0185,
     0.017987
    ],
    "mean": 0.017581,
    "sd": 0.0050284,
    "t": 8.5643,
    "p_one_sided": 0.0001788,
    "ci95": [
     0.012303,
     0.022859
    ],
    "positive": 6,
    "exceeds_2sd": true,
    "p_holm": 0.00035761
   },
   "matched_steps": {
    "n": 6,
    "diffs": [
     0.0047428,
     0.022306,
     0.033625,
     0.011766,
     0.027278,
     0.017799
    ],
    "mean": 0.019586,
    "sd": 0.010472,
    "t": 4.5813,
    "p_one_sided": 0.0029702,
    "ci95": [
     0.0085945,
     0.030578
    ],
    "positive": 6,
    "exceeds_2sd": false
   },
   "matched_acc": {
    "n": 6,
    "diffs": [
     -0.010813,
     -0.015199,
     -0.001012,
     -0.0030593,
     -0.0098376,
     0.011811
    ],
    "mean": -0.0046851,
    "sd": 0.0096219,
    "t": -1.1927,
    "p_one_sided": 0.85675,
    "ci95": [
     -0.014784,
     0.0054141
    ],
    "positive": 1,
    "exceeds_2sd": false
   },
   "reading": "B forgets more than C per unit move (n = 6)"
  }
 },
 "sft_sign_test": {
  "positive": 21,
  "n": 21,
  "p_one_sided": 4.7684e-07
 },
 "rl": {
  "matched_lr": {
   "3e-05": {
    "n": 6,
    "diffs": [
     0.0026751,
     0.0019877,
     0.00071426,
     0.0028067,
     0.0035608,
     0.0016449
    ],
    "mean": 0.0022316,
    "sd": 0.001,
    "t": 5.4662,
    "p_one_sided": 0.0013948,
    "ci95": [
     0.001182,
     0.0032812
    ],
    "positive": 6,
    "exceeds_2sd": true
   },
   "1e-05": {
    "n": 6,
    "diffs": [
     0.00022086,
     -0.00052458,
     0.00037094,
     0.00012648,
     8.4462e-05,
     0.00053816
    ],
    "mean": 0.00013605,
    "sd": 0.00036421,
    "t": 0.91503,
    "p_one_sided": 0.20108,
    "ci95": [
     -0.00024622,
     0.00051833
    ],
    "positive": 5,
    "exceeds_2sd": false
   },
   "1e-04": {
    "n": 3,
    "diffs": [
     0.0029547,
     -0.0072742,
     0.023863
    ],
    "mean": 0.0065145,
    "sd": 0.015871,
    "t": 0.71095,
    "p_one_sided": 0.27542,
    "ci95": [
     -0.032914,
     0.045943
    ],
    "positive": 2,
    "exceeds_2sd": false
   }
  },
  "matched_norm_3e-5": {
   "n": 6,
   "diffs": [
    0.0032665,
    0.002671,
    0.0018452,
    0.0031927,
    0.0038963,
    0.0023837
   ],
   "mean": 0.0028759,
   "sd": 0.00072675,
   "t": 9.6932,
   "p_one_sided": 9.9232e-05,
   "ci95": [
    0.0021131,
    0.0036387
   ],
   "positive": 6,
   "exceeds_2sd": true
  }
 }
}
```

## 29. 2026-12-30 11:53 — Mediation 36 (A3.15/A27)

**Inputs** (runs and parameters):

```json
{"points": "6 doses x 6 seeds (Phase 1 seeds 0-2, W6 seeds 3-5), per LR"}
```

**Result:**

```json
{
 "3e-05": {
  "n": 36,
  "raw_spearman": {
   "rho": 0.31473,
   "df": 34,
   "p": 0.061547
  },
  "partial_given_pass1": {
   "rho": -0.57555,
   "t": -4.0431,
   "df": 33,
   "p": 0.00029769
  },
  "partial_given_pass64": {
   "rho": -0.063311,
   "t": -0.36443,
   "df": 33,
   "p": 0.71786
  }
 },
 "1e-05": {
  "n": 36,
  "raw_spearman": {
   "rho": 0.72022,
   "df": 34,
   "p": 7.3397e-07
  },
  "partial_given_pass1": {
   "rho": 0.13977,
   "t": 0.81086,
   "df": 33,
   "p": 0.42325
  },
  "partial_given_pass64": {
   "rho": 0.56593,
   "t": 3.9432,
   "df": 33,
   "p": 0.00039519
  }
 }
}
```

## 30. 2026-12-30 11:53 — Mediation 36 seed-stratified (A29.4)

**Inputs** (runs and parameters):

```json
{"points": "6 doses x 6 seeds, seed fixed effects, dose permuted within seed"}
```

**Result:**

```json
{
 "3e-05": {
  "n": 36,
  "seeds": 6,
  "slope_on_pre_pass1": 0.059161,
  "rho_dose_resid": 0.053234,
  "p_perm_resid": 0.77902,
  "rho_dose_within_seed": 0.72179,
  "p_perm_within_seed": 9.999e-05,
  "draws": 10000
 },
 "1e-05": {
  "n": 36,
  "seeds": 6,
  "slope_on_pre_pass1": 0.16976,
  "rho_dose_resid": 0.38203,
  "p_perm_resid": 0.036396,
  "rho_dose_within_seed": 0.96291,
  "p_perm_within_seed": 9.999e-05,
  "draws": 10000
 }
}
```

## 31. 2026-12-30 12:02 — W7 sign check (A20/A24)

**Inputs** (runs and parameters):

```json
{"noise": "Track S RL-seed sd {'A': 0.04510791237352389, 'B': 0.001252832382677462}"}
```

**Result:**

```json
{
 "signs": {
  "A-B@300": {
   "step": 300,
   "track_s": -0.23755,
   "track_n": -0.06722,
   "verdict": "same sign as Track N"
  },
  "C-B@300": {
   "step": 300,
   "track_s": 0.0029297,
   "track_n": -0.02596,
   "verdict": "within noise"
  },
  "D-B@300": {
   "step": 300,
   "track_s": -0.012939,
   "track_n": -0.0013835,
   "verdict": "within noise"
  },
  "A-B@saturation": {
   "step": 1500,
   "track_s": -0.18368,
   "track_n": -0.01709,
   "verdict": "same sign as Track N"
  },
  "C-B@saturation": {
   "step": 1500,
   "track_s": 0.0084635,
   "track_n": 0.0061035,
   "verdict": "within noise"
  },
  "D-B@saturation": {
   "step": 1500,
   "track_s": 0.0011393,
   "track_n": null,
   "verdict": "within noise"
  }
 },
 "saturation_step": 1500
}
```

## 32. 2026-12-30 16:01 — A28/A29 robustness of the forgetting claims (exploratory)

**Inputs** (runs and parameters):

```json
{"runs": "SFT w2, w2x, w2y; RL W1, W1b"}
```

**Result:**

```json
{
 "sft": {
  "3e-5": {
   "matched_norm": {
    "n": 6,
    "diffs": [
     0.0010304,
     0.0005777,
     0.00077834,
     0.0013133,
     0.00070525,
     0.0019055
    ],
    "mean": 0.0010518,
    "sd": 0.00049341,
    "t": 5.2213,
    "p_one_sided": 0.0017031,
    "ci95": [
     0.00053387,
     0.0015697
    ],
    "positive": 6,
    "exceeds_2sd": true,
    "p_holm": 0.0017031
   },
   "matched_steps": {
    "n": 6,
    "diffs": [
     0.00041794,
     -7.3162e-05,
     -0.00026375,
     0.00047848,
     0.00017272,
     0.0013672
    ],
    "mean": 0.00034991,
    "sd": 0.00057324,
    "t": 1.4952,
    "p_one_sided": 0.097555,
    "ci95": [
     -0.00025177,
     0.00095158
    ],
    "positive": 4,
    "exceeds_2sd": false
   },
   "matched_acc": {
    "n": 6,
    "diffs": [
     -0.00079389,
     -0.0010966,
     -0.00089541,
     -0.00057367,
     -0.00020724,
     0.00021268
    ],
    "mean": -0.00055902,
    "sd": 0.00048514,
    "t": -2.8225,
    "p_one_sided": 0.9815,
    "ci95": [
     -0.0010682,
     -4.9819e-05
    ],
    "positive": 1,
    "exceeds_2sd": false
   },
   "reading": "B forgets more than C per unit move (n = 6)"
  },
  "1e-4": {
   "matched_norm": {
    "n": 6,
    "diffs": [
     0.005001,
     0.0058542,
     0.0045716,
     0.0064389,
     0.004766,
     0.0057492
    ],
    "mean": 0.0053968,
    "sd": 0.00072867,
    "t": 18.142,
    "p_one_sided": 4.6755e-06,
    "ci95": [
     0.004632,
     0.0061616
    ],
    "positive": 6,
    "exceeds_2sd": true,
    "p_holm": 1.4026e-05
   },
   "matched_steps": {
    "n": 6,
    "diffs": [
     0.0025941,
     0.0042441,
     0.0013054,
     0.0031339,
     0.0032605,
     0.0037642
    ],
    "mean": 0.0030504,
    "sd": 0.0010236,
    "t": 7.2995,
    "p_one_sided": 0.00037776,
    "ci95": [
     0.001976,
     0.0041247
    ],
    "positive": 6,
    "exceeds_2sd": true
   },
   "matched_acc": {
    "n": 6,
    "diffs": [
     0.0023555,
     -0.0019752,
     0.00030189,
     0.0016363,
     0.0026668,
     0.004648
    ],
    "mean": 0.0016055,
    "sd": 0.0022569,
    "t": 1.7426,
    "p_one_sided": 0.070936,
    "ci95": [
     -0.00076327,
     0.0039744
    ],
    "positive": 5,
    "exceeds_2sd": false
   },
   "reading": "B forgets more than C per unit move (n = 6)"
  },
  "2e-4": {
   "matched_norm": {
    "n": 6,
    "diffs": [
     0.0071649,
     0.011709,
     0.0057776,
     0.012614,
     0.0085754,
     0.0086791
    ],
    "mean": 0.0090865,
    "sd": 0.0026224,
    "t": 8.4875,
    "p_one_sided": 0.00018657,
    "ci95": [
     0.0063341,
     0.011839
    ],
    "positive": 6,
    "exceeds_2sd": true
   },
   "matched_steps": {
    "n": 6,
    "diffs": [
     0.0039853,
     0.0095542,
     -0.0023646,
     0.0077547,
     0.0072632,
     0.0074235
    ],
    "mean": 0.0056027,
    "sd": 0.0042991,
    "t": 3.1922,
    "p_one_sided": 0.012102,
    "ci95": [
     0.0010903,
     0.010115
    ],
    "positive": 5,
    "exceeds_2sd": false
   },
   "matched_acc": {
    "n": 6,
    "diffs": [
     -0.0022682,
     0.0052668,
     -0.0063565,
     -0.0024568,
     -0.0041297,
     0.0054394
    ],
    "mean": -0.00075082,
    "sd": 0.0049514,
    "t": -0.37143,
    "p_one_sided": 0.63723,
    "ci95": [
     -0.0059478,
     0.0044462
    ],
    "positive": 2,
    "exceeds_2sd": false
   },
   "reading": null
  },
  "3e-4": {
   "matched_norm": {
    "n": 6,
    "diffs": [
     0.0083392,
     0.02306,
     0.016928,
     0.020673,
     0.0185,
     0.017987
    ],
    "mean": 0.017581,
    "sd": 0.0050284,
    "t": 8.5643,
    "p_one_sided": 0.0001788,
    "ci95": [
     0.012303,
     0.022859
    ],
    "positive": 6,
    "exceeds_2sd": true,
    "p_holm": 0.00035761
   },
   "matched_steps": {
    "n": 6,
    "diffs": [
     0.0047428,
     0.022306,
     0.033625,
     0.011766,
     0.027278,
     0.017799
    ],
    "mean": 0.019586,
    "sd": 0.010472,
    "t": 4.5813,
    "p_one_sided": 0.0029702,
    "ci95": [
     0.0085945,
     0.030578
    ],
    "positive": 6,
    "exceeds_2sd": false
   },
   "matched_acc": {
    "n": 6,
    "diffs": [
     -0.010813,
     -0.015199,
     -0.001012,
     -0.0030593,
     -0.0098376,
     0.011811
    ],
    "mean": -0.0046851,
    "sd": 0.0096219,
    "t": -1.1927,
    "p_one_sided": 0.85675,
    "ci95": [
     -0.014784,
     0.0054141
    ],
    "positive": 1,
    "exceeds_2sd": false
   },
   "reading": "B forgets more than C per unit move (n = 6)"
  }
 },
 "sft_sign_test": {
  "positive": 24,
  "n": 24,
  "p_one_sided": 5.9605e-08
 },
 "rl": {
  "matched_lr": {
   "3e-05": {
    "n": 6,
    "diffs": [
     0.0026751,
     0.0019877,
     0.00071426,
     0.0028067,
     0.0035608,
     0.0016449
    ],
    "mean": 0.0022316,
    "sd": 0.001,
    "t": 5.4662,
    "p_one_sided": 0.0013948,
    "ci95": [
     0.001182,
     0.0032812
    ],
    "positive": 6,
    "exceeds_2sd": true
   },
   "1e-05": {
    "n": 6,
    "diffs": [
     0.00022086,
     -0.00052458,
     0.00037094,
     0.00012648,
     8.4462e-05,
     0.00053816
    ],
    "mean": 0.00013605,
    "sd": 0.00036421,
    "t": 0.91503,
    "p_one_sided": 0.20108,
    "ci95": [
     -0.00024622,
     0.00051833
    ],
    "positive": 5,
    "exceeds_2sd": false
   },
   "1e-04": {
    "n": 3,
    "diffs": [
     0.0029547,
     -0.0072742,
     0.023863
    ],
    "mean": 0.0065145,
    "sd": 0.015871,
    "t": 0.71095,
    "p_one_sided": 0.27542,
    "ci95": [
     -0.032914,
     0.045943
    ],
    "positive": 2,
    "exceeds_2sd": false
   }
  },
  "matched_norm_3e-5": {
   "n": 6,
   "diffs": [
    0.0032665,
    0.002671,
    0.0018452,
    0.0031927,
    0.0038963,
    0.0023837
   ],
   "mean": 0.0028759,
   "sd": 0.00072675,
   "t": 9.6932,
   "p_one_sided": 9.9232e-05,
   "ci95": [
    0.0021131,
    0.0036387
   ],
   "positive": 6,
   "exceeds_2sd": true
  }
 }
}
```

## 33. 2026-12-30 16:01 — A32 exploratory checks of the per-unit-move reading

**Inputs** (runs and parameters):

```json
{"runs": "w7 (Track S SFT), w6m"}
```

**Result:**

```json
{
 "A32.1_track_s": {
  "1e-5": {
   "fwe": {
    "n": 3,
    "diffs": [
     -8.77e-05,
     2.1052e-05,
     4.7216e-05
    ],
    "mean": -6.4777e-06,
    "sd": 7.1547e-05,
    "t": -0.15681,
    "p_one_sided": 0.5551,
    "ci95": [
     -0.00018422,
     0.00017127
    ],
    "positive": 2,
    "exceeds_2sd": false,
    "p_holm": 0.5551
   },
   "mix": {
    "n": 3,
    "diffs": [
     1.163e-05,
     7.3949e-05,
     8.8263e-05
    ],
    "mean": 5.7947e-05,
    "sd": 4.0745e-05,
    "t": 2.4633,
    "p_one_sided": 0.066382,
    "ci95": [
     -4.3278e-05,
     0.00015917
    ],
    "positive": 3,
    "exceeds_2sd": false
   },
   "reading": "no difference shown (n = 3 SFT seeds)"
  },
  "3e-5": {
   "fwe": {
    "n": 3,
    "diffs": [
     0.0003754,
     0.00044744,
     0.00038053
    ],
    "mean": 0.00040112,
    "sd": 4.019e-05,
    "t": 17.287,
    "p_one_sided": 0.0016647,
    "ci95": [
     0.00030128,
     0.00050097
    ],
    "positive": 3,
    "exceeds_2sd": true,
    "p_holm": 0.0049942
   },
   "mix": {
    "n": 3,
    "diffs": [
     0.00050876,
     0.00075957,
     0.00058139
    ],
    "mean": 0.00061657,
    "sd": 0.00012905,
    "t": 8.2753,
    "p_one_sided": 0.0071452,
    "ci95": [
     0.00029597,
     0.00093718
    ],
    "positive": 3,
    "exceeds_2sd": true
   },
   "reading": "B_S forgets more than C_S per unit move (n = 3 SFT seeds)"
  },
  "1e-4": {
   "fwe": {
    "n": 3,
    "diffs": [
     0.00080062,
     0.00030568,
     0.00022505
    ],
    "mean": 0.00044378,
    "sd": 0.00031165,
    "t": 2.4664,
    "p_one_sided": 0.066244,
    "ci95": [
     -0.00033045,
     0.001218
    ],
    "positive": 3,
    "exceeds_2sd": false,
    "p_holm": 0.13249
   },
   "mix": {
    "n": 3,
    "diffs": [
     0.0015567,
     0.0014688,
     0.0010096
    ],
    "mean": 0.001345,
    "sd": 0.00029379,
    "t": 7.9296,
    "p_one_sided": 0.007767,
    "ci95": [
     0.00061515,
     0.0020749
    ],
    "positive": 3,
    "exceeds_2sd": true
   },
   "reading": "no difference shown (n = 3 SFT seeds)"
  }
 },
 "A32.2_rl_matched_direct": {
  "n": 6,
  "diffs": [
   0.0030222,
   0.0029692,
   0.0026171,
   0.003373,
   0.0037706,
   0.0022465
  ],
  "mean": 0.0029998,
  "sd": 0.00053828,
  "t": 13.651,
  "p_one_sided": 1.8917e-05,
  "ci95": [
   0.0024348,
   0.0035648
  ],
  "positive": 6,
  "exceeds_2sd": true,
  "reading": "B forgets more than C at a matched RL move (n = 6)"
 },
 "A32.5_sft_seed_spread": {
  "mean_abs_sft_seed_diff": 0.00078243
 }
}
```

## 34. 2026-12-30 16:01 — A30 same-direction probe (exploratory)

**Inputs** (runs and parameters):

```json
{"runs": "RL 3e-5 finals of B, C x seeds 0-2"}
```

**Result:**

```json
{
 "reading": "mixed",
 "summary": "mixed (A30's reading, 6 seeds): R = ΔL(B + t·dC) / ΔL(C + t·dB) at t = 1: 1.28, 1.19, 1.93, 2.14, 1.61, 2.80; t = 2: 1.30, 1.38, 1.82, 1.77, 1.51, 2.24; random direction: 1.03, 0.73, -3.72, 0.71, 1.18, 2.60.",
 "R": {
  "0": {
   "0.5": 1.2474,
   "1": 1.2757,
   "2": 1.3029
  },
  "1": {
   "0.5": 0.94194,
   "1": 1.1931,
   "2": 1.3811
  },
  "2": {
   "0.5": 2.3432,
   "1": 1.9336,
   "2": 1.8202
  },
  "3": {
   "0.5": 4.2037,
   "1": 2.1361,
   "2": 1.7664
  },
  "4": {
   "0.5": 2.0449,
   "1": 1.6122,
   "2": 1.5094
  },
  "5": {
   "0.5": 6.7215,
   "1": 2.7979,
   "2": 2.2434
  }
 }
}
```

## 35. 2026-12-30 18:41 — A28/A29 robustness of the forgetting claims (exploratory)

**Inputs** (runs and parameters):

```json
{"runs": "SFT w2, w2x, w2y; RL W1, W1b"}
```

**Result:**

```json
{
 "sft": {
  "3e-5": {
   "matched_norm": {
    "n": 6,
    "diffs": [
     0.0010304,
     0.0005777,
     0.00077834,
     0.0013133,
     0.00070525,
     0.0019055
    ],
    "mean": 0.0010518,
    "sd": 0.00049341,
    "t": 5.2213,
    "p_one_sided": 0.0017031,
    "ci95": [
     0.00053387,
     0.0015697
    ],
    "positive": 6,
    "exceeds_2sd": true,
    "p_holm": 0.0017031
   },
   "matched_steps": {
    "n": 6,
    "diffs": [
     0.00041794,
     -7.3162e-05,
     -0.00026375,
     0.00047848,
     0.00017272,
     0.0013672
    ],
    "mean": 0.00034991,
    "sd": 0.00057324,
    "t": 1.4952,
    "p_one_sided": 0.097555,
    "ci95": [
     -0.00025177,
     0.00095158
    ],
    "positive": 4,
    "exceeds_2sd": false
   },
   "matched_acc": {
    "n": 6,
    "diffs": [
     -0.00079389,
     -0.0010966,
     -0.00089541,
     -0.00057367,
     -0.00020724,
     0.00021268
    ],
    "mean": -0.00055902,
    "sd": 0.00048514,
    "t": -2.8225,
    "p_one_sided": 0.9815,
    "ci95": [
     -0.0010682,
     -4.9819e-05
    ],
    "positive": 1,
    "exceeds_2sd": false
   },
   "reading": "B forgets more than C per unit move (n = 6)"
  },
  "1e-4": {
   "matched_norm": {
    "n": 6,
    "diffs": [
     0.005001,
     0.0058542,
     0.0045716,
     0.0064389,
     0.004766,
     0.0057492
    ],
    "mean": 0.0053968,
    "sd": 0.00072867,
    "t": 18.142,
    "p_one_sided": 4.6755e-06,
    "ci95": [
     0.004632,
     0.0061616
    ],
    "positive": 6,
    "exceeds_2sd": true,
    "p_holm": 1.4026e-05
   },
   "matched_steps": {
    "n": 6,
    "diffs": [
     0.0025941,
     0.0042441,
     0.0013054,
     0.0031339,
     0.0032605,
     0.0037642
    ],
    "mean": 0.0030504,
    "sd": 0.0010236,
    "t": 7.2995,
    "p_one_sided": 0.00037776,
    "ci95": [
     0.001976,
     0.0041247
    ],
    "positive": 6,
    "exceeds_2sd": true
   },
   "matched_acc": {
    "n": 6,
    "diffs": [
     0.0023555,
     -0.0019752,
     0.00030189,
     0.0016363,
     0.0026668,
     0.004648
    ],
    "mean": 0.0016055,
    "sd": 0.0022569,
    "t": 1.7426,
    "p_one_sided": 0.070936,
    "ci95": [
     -0.00076327,
     0.0039744
    ],
    "positive": 5,
    "exceeds_2sd": false
   },
   "reading": "B forgets more than C per unit move (n = 6)"
  },
  "2e-4": {
   "matched_norm": {
    "n": 6,
    "diffs": [
     0.0071649,
     0.011709,
     0.0057776,
     0.012614,
     0.0085754,
     0.0086791
    ],
    "mean": 0.0090865,
    "sd": 0.0026224,
    "t": 8.4875,
    "p_one_sided": 0.00018657,
    "ci95": [
     0.0063341,
     0.011839
    ],
    "positive": 6,
    "exceeds_2sd": true
   },
   "matched_steps": {
    "n": 6,
    "diffs": [
     0.0039853,
     0.0095542,
     -0.0023646,
     0.0077547,
     0.0072632,
     0.0074235
    ],
    "mean": 0.0056027,
    "sd": 0.0042991,
    "t": 3.1922,
    "p_one_sided": 0.012102,
    "ci95": [
     0.0010903,
     0.010115
    ],
    "positive": 5,
    "exceeds_2sd": false
   },
   "matched_acc": {
    "n": 6,
    "diffs": [
     -0.0022682,
     0.0052668,
     -0.0063565,
     -0.0024568,
     -0.0041297,
     0.0054394
    ],
    "mean": -0.00075082,
    "sd": 0.0049514,
    "t": -0.37143,
    "p_one_sided": 0.63723,
    "ci95": [
     -0.0059478,
     0.0044462
    ],
    "positive": 2,
    "exceeds_2sd": false
   },
   "reading": null
  },
  "3e-4": {
   "matched_norm": {
    "n": 6,
    "diffs": [
     0.0083392,
     0.02306,
     0.016928,
     0.020673,
     0.0185,
     0.017987
    ],
    "mean": 0.017581,
    "sd": 0.0050284,
    "t": 8.5643,
    "p_one_sided": 0.0001788,
    "ci95": [
     0.012303,
     0.022859
    ],
    "positive": 6,
    "exceeds_2sd": true,
    "p_holm": 0.00035761
   },
   "matched_steps": {
    "n": 6,
    "diffs": [
     0.0047428,
     0.022306,
     0.033625,
     0.011766,
     0.027278,
     0.017799
    ],
    "mean": 0.019586,
    "sd": 0.010472,
    "t": 4.5813,
    "p_one_sided": 0.0029702,
    "ci95": [
     0.0085945,
     0.030578
    ],
    "positive": 6,
    "exceeds_2sd": false
   },
   "matched_acc": {
    "n": 6,
    "diffs": [
     -0.010813,
     -0.015199,
     -0.001012,
     -0.0030593,
     -0.0098376,
     0.011811
    ],
    "mean": -0.0046851,
    "sd": 0.0096219,
    "t": -1.1927,
    "p_one_sided": 0.85675,
    "ci95": [
     -0.014784,
     0.0054141
    ],
    "positive": 1,
    "exceeds_2sd": false
   },
   "reading": "B forgets more than C per unit move (n = 6)"
  }
 },
 "sft_sign_test": {
  "positive": 24,
  "n": 24,
  "p_one_sided": 5.9605e-08
 },
 "rl": {
  "matched_lr": {
   "3e-05": {
    "n": 6,
    "diffs": [
     0.0026751,
     0.0019877,
     0.00071426,
     0.0028067,
     0.0035608,
     0.0016449
    ],
    "mean": 0.0022316,
    "sd": 0.001,
    "t": 5.4662,
    "p_one_sided": 0.0013948,
    "ci95": [
     0.001182,
     0.0032812
    ],
    "positive": 6,
    "exceeds_2sd": true
   },
   "1e-05": {
    "n": 6,
    "diffs": [
     0.00022086,
     -0.00052458,
     0.00037094,
     0.00012648,
     8.4462e-05,
     0.00053816
    ],
    "mean": 0.00013605,
    "sd": 0.00036421,
    "t": 0.91503,
    "p_one_sided": 0.20108,
    "ci95": [
     -0.00024622,
     0.00051833
    ],
    "positive": 5,
    "exceeds_2sd": false
   },
   "1e-04": {
    "n": 6,
    "diffs": [
     0.0029547,
     -0.0072742,
     0.023863,
     0.018094,
     0.012851,
     0.0091311
    ],
    "mean": 0.0099366,
    "sd": 0.011087,
    "t": 2.1954,
    "p_one_sided": 0.039779,
    "ci95": [
     -0.0017003,
     0.021573
    ],
    "positive": 5,
    "exceeds_2sd": false
   }
  },
  "matched_norm_3e-5": {
   "n": 6,
   "diffs": [
    0.0032665,
    0.002671,
    0.0018452,
    0.0031927,
    0.0038963,
    0.0023837
   ],
   "mean": 0.0028759,
   "sd": 0.00072675,
   "t": 9.6932,
   "p_one_sided": 9.9232e-05,
   "ci95": [
    0.0021131,
    0.0036387
   ],
   "positive": 6,
   "exceeds_2sd": true
  }
 }
}
```

## 36. 2026-12-30 18:41 — A32/A33 exploratory checks of the per-unit-move reading

**Inputs** (runs and parameters):

```json
{"runs": "w7 (Track S SFT), w6m, w6 1e-4, w1c"}
```

**Result:**

```json
{
 "A32.1_track_s": {
  "1e-5": {
   "fwe": {
    "n": 3,
    "diffs": [
     -8.77e-05,
     2.1052e-05,
     4.7216e-05
    ],
    "mean": -6.4777e-06,
    "sd": 7.1547e-05,
    "t": -0.15681,
    "p_one_sided": 0.5551,
    "ci95": [
     -0.00018422,
     0.00017127
    ],
    "positive": 2,
    "exceeds_2sd": false,
    "p_holm": 0.5551
   },
   "mix": {
    "n": 3,
    "diffs": [
     1.163e-05,
     7.3949e-05,
     8.8263e-05
    ],
    "mean": 5.7947e-05,
    "sd": 4.0745e-05,
    "t": 2.4633,
    "p_one_sided": 0.066382,
    "ci95": [
     -4.3278e-05,
     0.00015917
    ],
    "positive": 3,
    "exceeds_2sd": false
   },
   "reading": "no difference shown (n = 3 SFT seeds)"
  },
  "3e-5": {
   "fwe": {
    "n": 3,
    "diffs": [
     0.0003754,
     0.00044744,
     0.00038053
    ],
    "mean": 0.00040112,
    "sd": 4.019e-05,
    "t": 17.287,
    "p_one_sided": 0.0016647,
    "ci95": [
     0.00030128,
     0.00050097
    ],
    "positive": 3,
    "exceeds_2sd": true,
    "p_holm": 0.0049942
   },
   "mix": {
    "n": 3,
    "diffs": [
     0.00050876,
     0.00075957,
     0.00058139
    ],
    "mean": 0.00061657,
    "sd": 0.00012905,
    "t": 8.2753,
    "p_one_sided": 0.0071452,
    "ci95": [
     0.00029597,
     0.00093718
    ],
    "positive": 3,
    "exceeds_2sd": true
   },
   "reading": "B_S forgets more than C_S per unit move (n = 3 SFT seeds)"
  },
  "1e-4": {
   "fwe": {
    "n": 3,
    "diffs": [
     0.00080062,
     0.00030568,
     0.00022505
    ],
    "mean": 0.00044378,
    "sd": 0.00031165,
    "t": 2.4664,
    "p_one_sided": 0.066244,
    "ci95": [
     -0.00033045,
     0.001218
    ],
    "positive": 3,
    "exceeds_2sd": false,
    "p_holm": 0.13249
   },
   "mix": {
    "n": 3,
    "diffs": [
     0.0015567,
     0.0014688,
     0.0010096
    ],
    "mean": 0.001345,
    "sd": 0.00029379,
    "t": 7.9296,
    "p_one_sided": 0.007767,
    "ci95": [
     0.00061515,
     0.0020749
    ],
    "positive": 3,
    "exceeds_2sd": true
   },
   "reading": "no difference shown (n = 3 SFT seeds)"
  }
 },
 "A32.2_rl_matched_direct": {
  "n": 6,
  "diffs": [
   0.0030222,
   0.0029692,
   0.0026171,
   0.003373,
   0.0037706,
   0.0022465
  ],
  "mean": 0.0029998,
  "sd": 0.00053828,
  "t": 13.651,
  "p_one_sided": 1.8917e-05,
  "ci95": [
   0.0024348,
   0.0035648
  ],
  "positive": 6,
  "exceeds_2sd": true,
  "reading": "B forgets more than C at a matched RL move (n = 6)"
 },
 "A32.5_sft_seed_spread": {
  "mean_abs_sft_seed_diff": 0.00078243
 },
 "A33.1_rl_small_move": {
  "n": 6,
  "diffs": [
   0.00047313,
   0.00011369,
   0.00062105,
   0.00057535,
   0.00042939,
   0.00087242
  ],
  "mean": 0.00051417,
  "sd": 0.00025011,
  "t": 5.0356,
  "p_one_sided": 0.0019908,
  "ci95": [
   0.00025165,
   0.00077668
  ],
  "positive": 6,
  "exceeds_2sd": true,
  "reading": "B forgets more than C at a matched small RL move (n = 6)",
  "interp": {
   "n": 6,
   "diffs": [
    0.00049519,
    0.00013362,
    0.00061868,
    0.00058955,
    0.00043801,
    0.00097822
   ],
   "mean": 0.00054221,
   "sd": 0.00027503,
   "t": 4.8291,
   "p_one_sided": 0.0023802,
   "ci95": [
    0.00025354,
    0.00083088
   ],
   "positive": 6,
   "exceeds_2sd": false
  }
 },
 "A33.2_rl_matched_lr_1e-4": {
  "n": 6,
  "diffs": [
   0.0029547,
   -0.0072742,
   0.023863,
   0.018094,
   0.012851,
   0.0091311
  ],
  "mean": 0.0099366,
  "sd": 0.011087,
  "t": 2.1954,
  "p_one_sided": 0.039779,
  "ci95": [
   -0.0017003,
   0.021573
  ],
  "positive": 5,
  "exceeds_2sd": false
 },
 "A33.2_rl_matched_norm_1e-4": {
  "n": 6,
  "diffs": [
   0.0055461,
   -0.0050902,
   0.026166,
   0.015762,
   0.02145,
   0.009916
  ],
  "mean": 0.012292,
  "sd": 0.011329,
  "t": 2.6577,
  "p_one_sided": 0.022503,
  "ci95": [
   0.00040107,
   0.024182
  ],
  "positive": 5,
  "exceeds_2sd": false,
  "without_no_gain_seeds": {
   "n": 5,
   "diffs": [
    0.0055461,
    0.026166,
    0.015762,
    0.02145,
    0.009916
   ],
   "mean": 0.015768,
   "sd": 0.0083536,
   "t": 4.2207,
   "p_one_sided": 0.0067348,
   "ci95": [
    0.0053973,
    0.026139
   ],
   "positive": 5,
   "exceeds_2sd": false
  }
 }
}
```
