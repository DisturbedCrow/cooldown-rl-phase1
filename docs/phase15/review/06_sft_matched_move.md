# 6. Forgetting at a matched move — SFT (A28, A29, A32)

*Why this page exists: G3 compared B and C at matched in-distribution accuracy. B starts near C's final accuracy, so G3 reads B after a few SFT steps and C after all 300, and at the same LR B also moves less in weight space. A29 (written before seeds 3–5's data) adds B − C at matched update norm as the primary robustness statistic. The figures show the per-seed trajectories behind every number.*

![Cooled-down B forgets more than constant-LR C once the move is matched](https://raw.githubusercontent.com/DisturbedCrow/cooldown-rl-phase1/master/analysis/phase15/fig/review/01_headline_matched_move.png)

*B − C forgetting (Δ `val_fwe`, held-out FineWeb-Edu loss) when both arms have moved the same distance in weight space, against that distance. Left: SFT at four LRs (interpolated on each run's 25-step eval grid, A29.1). Right: RL at three move sizes (A33.1 and A32.2 direct matches; A33.2 C interpolated between its 3e-5 and 1e-4 finals). The effect grows with the move under both methods.* Data: `results/phase15/robust/robust.json`. Script: [`analysis/phase15/review_figs.py`](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/phase15/review_figs.py).

![The SFT result depends on where B and C are compared](https://raw.githubusercontent.com/DisturbedCrow/cooldown-rl-phase1/master/analysis/phase15/fig/review/02_sft_three_statistics.png)

*G3 compared B and C at matched in-distribution accuracy (right column of each panel), which reads B after few SFT steps because B starts near C's final accuracy. At matched update norm (left column) or matched steps (middle) B forgets more at every LR above 3e-5.* Data: `results/phase15/robust/robust.json`. Script: [`analysis/phase15/review_figs.py`](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/phase15/review_figs.py).

## The tables (analysis/phase15/ROBUST.md, SFT part)

### SFT: B − C forgetting per LR

*From [analysis/phase15/ROBUST.md](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/phase15/ROBUST.md), section “SFT: B − C forgetting per LR”.*


| SFT LR | matched update norm (A29.1, primary) | matched steps (A28.1) | G3's matched accuracy | reading A29 | reading A28 |
| --- | --- | --- | --- | --- | --- |
| 3e-5 | +0.0011 ± 0.0005 (n 6, 6/6 > 0, one-sided p 0.002, Holm p 0.002; 95% CI [+0.0005, +0.0016]; 2-sd rule met) | +0.0003 ± 0.0006 (n 6, 4/6 > 0, one-sided p 0.098; 95% CI [-0.0003, +0.0010]; 2-sd rule not met) | -0.0006 ± 0.0005 (n 6, 1/6 > 0, one-sided p 0.982; 95% CI [-0.0011, -0.0000]; 2-sd rule not met) | B forgets more than C per unit move (n = 6) | no difference shown (n = 6) |
| 1e-4 | +0.0054 ± 0.0007 (n 6, 6/6 > 0, one-sided p < 0.001, Holm p < 0.001; 95% CI [+0.0046, +0.0062]; 2-sd rule met) | +0.0031 ± 0.0010 (n 6, 6/6 > 0, one-sided p < 0.001; 95% CI [+0.0020, +0.0041]; 2-sd rule met) | +0.0016 ± 0.0023 (n 6, 5/6 > 0, one-sided p 0.071; 95% CI [-0.0008, +0.0040]; 2-sd rule not met) | B forgets more than C per unit move (n = 6) | B forgets more than C at matched steps (n = 6) |
| 2e-4 | +0.0091 ± 0.0026 (n 6, 6/6 > 0, one-sided p < 0.001; 95% CI [+0.0063, +0.0118]; 2-sd rule met) | +0.0056 ± 0.0043 (n 6, 5/6 > 0, one-sided p 0.012; 95% CI [+0.0011, +0.0101]; 2-sd rule not met) | -0.0008 ± 0.0050 (n 6, 2/6 > 0, one-sided p 0.637; 95% CI [-0.0059, +0.0044]; 2-sd rule not met) | not in the Holm family (seeds 0–2 only) | — |
| 3e-4 | +0.0176 ± 0.0050 (n 6, 6/6 > 0, one-sided p < 0.001, Holm p < 0.001; 95% CI [+0.0123, +0.0229]; 2-sd rule met) | +0.0196 ± 0.0105 (n 6, 6/6 > 0, one-sided p 0.003; 95% CI [+0.0086, +0.0306]; 2-sd rule not met) | -0.0047 ± 0.0096 (n 6, 1/6 > 0, one-sided p 0.857; 95% CI [-0.0148, +0.0054]; 2-sd rule not met) | B forgets more than C per unit move (n = 6) | B forgets more than C at matched steps (n = 6) |

**A28.1:** The published direction (cooldown → more forgetting) appears at larger SFT moves at 81M; G3's NO-GO rests on the R8-picked LR and on G3's matched-accuracy read (A28.1's fixed text).

Sign test over every seed × LR pair (matched update norm): 24/24 positive, one-sided p = 0.0000.

**Per seed** (matched update norm; norms at step 300; B's and C's absolute `val_fwe` at step 0 → 300; LR-too-high flags):

| LR | seed | ‖Δθ‖ B / C | B − C at matched norm | at 300 steps | at matched acc. | `val_fwe` B (0 → 300) | `val_fwe` C (0 → 300) | pass1 B (0 → 300) | pass1 C (0 → 300) | flags |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 3e-5 | 0 | 3.01 / 3.85 | +0.0010 | +0.0004 | -0.0008 | 3.272 → 3.274 | 3.436 → 3.438 | 0.712 → 0.864 | 0.367 → 0.827 |  |
| 3e-5 | 1 | 3.06 / 3.95 | +0.0006 | -0.0001 | -0.0011 | 3.267 → 3.269 | 3.436 → 3.438 | 0.765 → 0.857 | 0.360 → 0.843 |  |
| 3e-5 | 2 | 3.34 / 4.18 | +0.0008 | -0.0003 | -0.0009 | 3.273 → 3.276 | 3.440 → 3.443 | 0.696 → 0.862 | 0.311 → 0.828 |  |
| 3e-5 | 3 | 3.39 / 4.30 | +0.0013 | +0.0005 | -0.0006 | 3.274 → 3.276 | 3.442 → 3.444 | 0.628 → 0.832 | 0.306 → 0.805 |  |
| 3e-5 | 4 | 3.26 / 4.00 | +0.0007 | +0.0002 | -0.0002 | 3.273 → 3.274 | 3.438 → 3.440 | 0.680 → 0.801 | 0.244 → 0.795 |  |
| 3e-5 | 5 | 3.17 / 4.22 | +0.0019 | +0.0014 | +0.0002 | 3.278 → 3.280 | 3.438 → 3.438 | 0.544 → 0.822 | 0.233 → 0.793 |  |
| 1e-4 | 0 | 6.99 / 8.84 | +0.0050 | +0.0026 | +0.0024 | 3.272 → 3.282 | 3.436 → 3.443 | 0.712 → 0.828 | 0.367 → 0.812 |  |
| 1e-4 | 1 | 7.22 / 8.43 | +0.0059 | +0.0042 | -0.0020 | 3.267 → 3.276 | 3.436 → 3.441 | 0.765 → 0.816 | 0.360 → 0.848 |  |
| 1e-4 | 2 | 7.59 / 9.13 | +0.0046 | +0.0013 | +0.0003 | 3.273 → 3.284 | 3.440 → 3.450 | 0.696 → 0.797 | 0.311 → 0.832 |  |
| 1e-4 | 3 | 7.69 / 9.60 | +0.0064 | +0.0031 | +0.0016 | 3.274 → 3.285 | 3.442 → 3.450 | 0.628 → 0.815 | 0.306 → 0.795 |  |
| 1e-4 | 4 | 7.47 / 8.52 | +0.0048 | +0.0033 | +0.0027 | 3.273 → 3.281 | 3.438 → 3.443 | 0.680 → 0.789 | 0.244 → 0.803 |  |
| 1e-4 | 5 | 7.95 / 9.14 | +0.0057 | +0.0038 | +0.0046 | 3.278 → 3.288 | 3.438 → 3.443 | 0.544 → 0.784 | 0.233 → 0.770 |  |
| 2e-4 | 0 | 12.84 / 14.83 | +0.0072 | +0.0040 | -0.0023 | 3.272 → 3.288 | 3.436 → 3.448 | 0.712 → 0.732 | 0.367 → 0.775 | B LR too high |
| 2e-4 | 1 | 12.99 / 14.54 | +0.0117 | +0.0096 | +0.0053 | 3.267 → 3.286 | 3.436 → 3.445 | 0.765 → 0.796 | 0.360 → 0.767 |  |
| 2e-4 | 2 | 12.95 / 15.59 | +0.0058 | -0.0024 | -0.0064 | 3.273 → 3.295 | 3.440 → 3.464 | 0.696 → 0.756 | 0.311 → 0.792 |  |
| 2e-4 | 3 | 14.00 / 16.04 | +0.0126 | +0.0078 | -0.0025 | 3.274 → 3.303 | 3.442 → 3.463 | 0.628 → 0.500 | 0.306 → 0.707 | B LR too high |
| 2e-4 | 4 | 14.62 / 15.69 | +0.0086 | +0.0073 | -0.0041 | 3.273 → 3.290 | 3.438 → 3.448 | 0.680 → 0.679 | 0.244 → 0.730 | B LR too high |
| 2e-4 | 5 | 15.39 / 15.99 | +0.0087 | +0.0074 | +0.0054 | 3.278 → 3.301 | 3.438 → 3.453 | 0.544 → 0.677 | 0.233 → 0.714 |  |
| 3e-4 | 0 | 18.42 / 21.13 | +0.0083 | +0.0047 | -0.0108 | 3.272 → 3.295 | 3.436 → 3.454 | 0.712 → 0.738 | 0.367 → 0.684 |  |
| 3e-4 | 1 | 19.56 / 19.94 | +0.0231 | +0.0223 | -0.0152 | 3.267 → 3.306 | 3.436 → 3.452 | 0.765 → 0.769 | 0.360 → 0.761 | B LR too high |
| 3e-4 | 2 | 24.74 / 22.08 | +0.0169 | +0.0336 | -0.0010 | 3.273 → 3.345 | 3.440 → 3.478 | 0.696 → 0.698 | 0.311 → 0.711 | B LR too high |
| 3e-4 | 3 | 20.32 / 23.21 | +0.0207 | +0.0118 | -0.0031 | 3.274 → 3.321 | 3.442 → 3.477 | 0.628 → 0.674 | 0.306 → 0.642 |  |
| 3e-4 | 4 | 23.96 / 21.68 | +0.0185 | +0.0273 | -0.0098 | 3.273 → 3.318 | 3.438 → 3.457 | 0.680 → 0.648 | 0.244 → 0.728 | B LR too high |
| 3e-4 | 5 | 20.55 / 20.83 | +0.0180 | +0.0178 | +0.0118 | 3.278 → 3.318 | 3.438 → 3.460 | 0.544 → 0.725 | 0.233 → 0.709 |  |

Forgetting per unit squared move (Δ `val_fwe` / ‖Δθ‖² at 300), B relative to C (B/C − 1):

- 3e-5: +2.2548 ± 3.6729 (n 6, 6/6 > 0, one-sided p 0.096; 95% CI [-1.6004, +6.1099]; 2-sd rule not met)
- 1e-4: +1.1486 ± 0.2798 (n 6, 6/6 > 0, one-sided p < 0.001; 95% CI [+0.8549, +1.4424]; 2-sd rule met)
- 2e-4: +0.8340 ± 0.4076 (n 6, 6/6 > 0, one-sided p 0.002; 95% CI [+0.4062, +1.2619]; 2-sd rule met)
- 3e-4: +0.8743 ± 0.3264 (n 6, 6/6 > 0, one-sided p < 0.001; 95% CI [+0.5317, +1.2170]; 2-sd rule met)

Seeds 0–2 vs seeds 3–5 (matched update norm):

- 3e-5: seeds 0–2 +0.0008 ± 0.0002 (n 3, 3/3 > 0, one-sided p 0.013; 95% CI [+0.0002, +0.0014]; 2-sd rule met); seeds 3–5 +0.0013 ± 0.0006 (n 3, 3/3 > 0, one-sided p 0.032; 95% CI [-0.0002, +0.0028]; 2-sd rule met)
- 1e-4: seeds 0–2 +0.0051 ± 0.0007 (n 3, 3/3 > 0, one-sided p 0.003; 95% CI [+0.0035, +0.0068]; 2-sd rule met); seeds 3–5 +0.0057 ± 0.0008 (n 3, 3/3 > 0, one-sided p 0.004; 95% CI [+0.0036, +0.0077]; 2-sd rule met)
- 2e-4: seeds 0–2 +0.0082 ± 0.0031 (n 3, 3/3 > 0, one-sided p 0.022; 95% CI [+0.0005, +0.0159]; 2-sd rule met); seeds 3–5 +0.0100 ± 0.0023 (n 3, 3/3 > 0, one-sided p 0.009; 95% CI [+0.0042, +0.0157]; 2-sd rule met)
- 3e-4: seeds 0–2 +0.0161 ± 0.0074 (n 3, 3/3 > 0, one-sided p 0.032; 95% CI [-0.0023, +0.0345]; 2-sd rule met); seeds 3–5 +0.0191 ± 0.0014 (n 3, 3/3 > 0, one-sided p < 0.001; 95% CI [+0.0155, +0.0226]; 2-sd rule met)

## Per-seed trajectories: Δ `val_fwe` against ‖Δθ‖

![SFT at LR 3e-5: forgetting against distance moved, per seed](https://raw.githubusercontent.com/DisturbedCrow/cooldown-rl-phase1/master/analysis/phase15/fig/review/03_sft_trajectories_lr3e-5.png)

*Each line is one SFT run (300 steps, eval every 25). At the same ‖Δθ‖ the cooled-down B (blue) sits above the constant-LR C (orange) when the dots separate; the vertical gap at the dashed line is the per-seed value plotted in figure 1.* Data: `results/phase15/w2*/p15-w2*-n-s*-{B,C}-lr3e-5/run/eval.jsonl`. Script: [`analysis/phase15/review_figs.py`](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/phase15/review_figs.py).

![SFT at LR 1e-4: forgetting against distance moved, per seed](https://raw.githubusercontent.com/DisturbedCrow/cooldown-rl-phase1/master/analysis/phase15/fig/review/03_sft_trajectories_lr1e-4.png)

*Each line is one SFT run (300 steps, eval every 25). At the same ‖Δθ‖ the cooled-down B (blue) sits above the constant-LR C (orange) when the dots separate; the vertical gap at the dashed line is the per-seed value plotted in figure 1.* Data: `results/phase15/w2*/p15-w2*-n-s*-{B,C}-lr1e-4/run/eval.jsonl`. Script: [`analysis/phase15/review_figs.py`](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/phase15/review_figs.py).

![SFT at LR 2e-4: forgetting against distance moved, per seed](https://raw.githubusercontent.com/DisturbedCrow/cooldown-rl-phase1/master/analysis/phase15/fig/review/03_sft_trajectories_lr2e-4.png)

*Each line is one SFT run (300 steps, eval every 25). At the same ‖Δθ‖ the cooled-down B (blue) sits above the constant-LR C (orange) when the dots separate; the vertical gap at the dashed line is the per-seed value plotted in figure 1.* Data: `results/phase15/w2*/p15-w2*-n-s*-{B,C}-lr2e-4/run/eval.jsonl`. Script: [`analysis/phase15/review_figs.py`](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/phase15/review_figs.py).

![SFT at LR 3e-4: forgetting against distance moved, per seed](https://raw.githubusercontent.com/DisturbedCrow/cooldown-rl-phase1/master/analysis/phase15/fig/review/03_sft_trajectories_lr3e-4.png)

*Each line is one SFT run (300 steps, eval every 25). At the same ‖Δθ‖ the cooled-down B (blue) sits above the constant-LR C (orange) when the dots separate; the vertical gap at the dashed line is the per-seed value plotted in figure 1.* Data: `results/phase15/w2*/p15-w2*-n-s*-{B,C}-lr3e-4/run/eval.jsonl`. Script: [`analysis/phase15/review_figs.py`](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/phase15/review_figs.py).

## G3's view: Δ `val_fwe` against pass@1

![SFT at LR 3e-5: forgetting against accuracy (G3's view)](https://raw.githubusercontent.com/DisturbedCrow/cooldown-rl-phase1/master/analysis/phase15/fig/review/04_sft_forgetting_vs_accuracy_lr3e-5.png)

*B starts much nearer `a*` than C, so G3 reads B early in its run and C at its end; this is why G3's statistic differs from the matched-norm one.* Data: `results/phase15/w2*/p15-w2*-n-s*-{B,C}-lr3e-5/run/eval.jsonl`. Script: [`analysis/phase15/review_figs.py`](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/phase15/review_figs.py).

![SFT at LR 1e-4: forgetting against accuracy (G3's view)](https://raw.githubusercontent.com/DisturbedCrow/cooldown-rl-phase1/master/analysis/phase15/fig/review/04_sft_forgetting_vs_accuracy_lr1e-4.png)

*B starts much nearer `a*` than C, so G3 reads B early in its run and C at its end; this is why G3's statistic differs from the matched-norm one.* Data: `results/phase15/w2*/p15-w2*-n-s*-{B,C}-lr1e-4/run/eval.jsonl`. Script: [`analysis/phase15/review_figs.py`](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/phase15/review_figs.py).

## Size context

![Size context: B's held-out loss stays below C's after every SFT run](https://raw.githubusercontent.com/DisturbedCrow/cooldown-rl-phase1/master/analysis/phase15/fig/review/15_absolute_val_fwe.png)

*B starts with lower held-out loss than C (cooldown) and is still lower after SFT; the B − C forgetting differences in figure 1 are small next to this gap.* Data: `results/phase15/robust/robust.json`. Script: [`analysis/phase15/review_figs.py`](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/phase15/review_figs.py).

*Sign test over every seed × LR pair at matched norm: 24/24 positive, one-sided p = 6e-08.*
