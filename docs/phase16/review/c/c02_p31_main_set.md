# 2. P3.1 — main task set, six seeds

## P3.1 — six-seed gaps (A 3e-5, B 1e-5, C 3e-5)

*From [analysis/phase16/PAPERC.md](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/phase16/PAPERC.md), section “P3.1 — six-seed gaps (A 3e-5, B 1e-5, C 3e-5)”.*


Seeds with all three arms: [0, 1, 2, 3, 4, 5].
- R1 at 300 (seeds 3–5): **continue: another 300 steps** — A rise +0.086 range 0.069, B rise +0.029 range 0.026, C rise +0.073 range 0.063; B-A gap +0.080 rise -0.057, B-C gap +0.019 rise -0.044, C-A gap +0.061 rise -0.014
- R1 at 600 (seeds 3–5): **continue: another 300 steps** — A rise +0.029 range 0.032, B rise +0.018 range 0.016, C rise +0.015 range 0.020; B-A gap +0.046 rise -0.011, B-C gap +0.007 rise +0.002, C-A gap +0.039 rise -0.014
- R1 at 900 (seeds 3–5): **continue: another 300 steps** — A rise +0.035 range 0.035, B rise +0.021 range 0.019, C rise +0.023 range 0.026; B-A gap +0.037 rise -0.014, B-C gap -0.009 rise -0.003, C-A gap +0.046 rise -0.011
- R1 at 1200 (seeds 3–5): **continue: another 300 steps** — A rise +0.013 range 0.017, B rise +0.017 range 0.015, C rise +0.006 range 0.012; B-A gap +0.032 rise +0.004, B-C gap -0.006 rise +0.011, C-A gap +0.038 rise -0.007
- R1 at 1500 (seeds 3–5): **cap reached: not saturated at 1,500 steps** — A rise +0.005 range 0.013, B rise +0.012 range 0.012, C rise +0.006 range 0.010; B-A gap +0.022 rise +0.007, B-C gap -0.011 rise +0.005, C-A gap +0.032 rise +0.002

| step | B − A | C − A | B − C | (B − A) − (C − A) |
| --- | --- | --- | --- | --- |
| 300 | +0.076 ± 0.026 (n 6, 6/6 > 0; 95% CI [+0.049, +0.103]) | +0.054 ± 0.020 (n 6, 6/6 > 0; 95% CI [+0.032, +0.075]) | +0.022 ± 0.016 (n 6, 5/6 > 0; 95% CI [+0.005, +0.039]) | +0.022 ± 0.016 (n 6, 5/6 > 0; 95% CI [+0.005, +0.039]) |
| 1500 | +0.019 ± 0.006 (n 6, 6/6 > 0; 95% CI [+0.014, +0.025]) | +0.028 ± 0.016 (n 6, 6/6 > 0; 95% CI [+0.011, +0.044]) | -0.008 ± 0.012 (n 6, 2/6 > 0; 95% CI [-0.021, +0.004]) | -0.008 ± 0.012 (n 6, 2/6 > 0; 95% CI [-0.021, +0.004]) |

![P3.1 main task set: pass@1 over 1,500 RL steps, six pretraining seeds](https://raw.githubusercontent.com/DisturbedCrow/cooldown-rl-phase1/master/analysis/phase16/fig/review/c01_main_set_pass1.png)

*Every eval point (every 25 steps) of every run. Seeds 0–2: Phase 1.5 W3c; seeds 3–5: W6 (B, C) and P3.1 (A).* Data: `results/phase15/w3c/*/eval.jsonl`, `results/phase15/w6/*/eval.jsonl`, `results/phase16/c/*/eval.jsonl`. Script: [`analysis/phase16/review_figs16.py`](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/phase16/review_figs16.py).

![P3.1 main task set: paired pass@1 gaps by step](https://raw.githubusercontent.com/DisturbedCrow/cooldown-rl-phase1/master/analysis/phase16/fig/review/c02_main_set_gaps.png)

*The gap curves behind PAPERC.md's P3.1 table and the R1 lines.* Data: `results/phase15/w3c/*/eval.jsonl`, `results/phase15/w6/*/eval.jsonl`, `results/phase16/c/*/eval.jsonl`. Script: [`analysis/phase16/review_figs16.py`](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/phase16/review_figs16.py).

![P3.1 main task set: every seed's A, B, C curves](https://raw.githubusercontent.com/DisturbedCrow/cooldown-rl-phase1/master/analysis/phase16/fig/review/c03_main_set_per_seed.png)

*Per-seed curves, so a reviewer can see whether a mean gap comes from every seed or from one.* Data: `results/phase15/w3c|w6/*/eval.jsonl`, `results/phase16/c/*/eval.jsonl`. Script: [`analysis/phase16/review_figs16.py`](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/phase16/review_figs16.py).

![P3.1 RL dynamics on the main set (every step, seed mean)](https://raw.githubusercontent.com/DisturbedCrow/cooldown-rl-phase1/master/analysis/phase16/fig/review/c10_main_set_dynamics.png)

*Entropy, KL, move and response length, for checking collapse or drift behind the pass@1 curves.* Data: `results/phase15/w3c|w6/*/steps.jsonl`, `results/phase16/c/*/steps.jsonl`. Script: [`analysis/phase16/review_figs16.py`](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/phase16/review_figs16.py).
