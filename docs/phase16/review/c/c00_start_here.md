# Phase 1.6 review pack — Paper C (Part 3)

*Built 2027-01-01 14:46 IST by [`tools/build_review16.py`](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/tools/build_review16.py) from the committed results. Every number comes from a committed log through a committed script; when a page and a generated table disagree, the table is right. Papers A and B have their own pack (main page).*

## What this pack is for

Paper C asks whether skipping the LR cooldown before RL changes what on-policy RL (Dr. GRPO) can reach: is the cooled-down B's early lead a head start that the others catch up with, a lasting advantage, or a handicap on harder tasks? The author's working title in PAPERC.md ("cooldown is a head start, not a handicap") is a reading, not a result; a reviewer should check it against the pages below. The last page lists where the reading could be wrong.

## Arms and runs

Track N, 81M, six pretraining seeds. **A** no cooldown (RL LR 3e-5), **B** LR cooldown (1e-5), **C** constant LR (3e-5 on the main set; 1e-5 on X1), **D** the average of C's snapshots (3e-5). Main task set: the Phase 1 arithmetic and sorting tasks; **X1** = a harder set (mul size 5 + sort size 10). Runs are 1,500 steps in 300-step segments (R1 in lockstep). 512 held-out problems, 8 samples at T = 1, every 25 steps.

## The generated readings (PAPERC.md)

- P3.1 seeds with all three arms: [0, 1, 2, 3, 4, 5]; P3.2 X1 seeds: [0, 1, 2]; P3.3 D seeds: [0, 1, 2, 3, 4, 5].
- **P3.2 reading (pre-registered words): B's lead at 300 is unsaturated at the cap.**
- **P3.3:** D saturated at step 600; D − B TOST there: equivalent.

### P3.1 six-seed gaps (PAPERC.md)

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

![P3.2 X1: paired pass@1 gaps by step](https://raw.githubusercontent.com/DisturbedCrow/cooldown-rl-phase1/master/analysis/phase16/fig/review/c05_x1_gaps.png)

*The gap curves behind PAPERC.md's P3.2 table (the reading “unsaturated at the cap”).* Data: `results/phase16/x1/*/eval.jsonl`. Script: [`analysis/phase16/review_figs16.py`](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/phase16/review_figs16.py).

## Where everything is

- Repository: [github.com/DisturbedCrow/cooldown-rl-phase1](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/) (branch master, public). Checkpoints: [vivek008g/cooldown-rl-phase1-ckpts](https://huggingface.co/vivek008g/cooldown-rl-phase1-ckpts) (public; `runs/<run>/checkpoints/step_NNNNNN/`).
- Pre-registration and amendments: [configs/phase16/PREREG.md](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/configs/phase16/PREREG.md). Job definitions: [configs/phase16/jobs/](https://github.com/DisturbedCrow/cooldown-rl-phase1/tree/master/configs/phase16/jobs/).
- Generated report (every table): [docs/PHASE16.md](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/docs/PHASE16.md); per-item tables: [analysis/phase16/](https://github.com/DisturbedCrow/cooldown-rl-phase1/tree/master/analysis/phase16/).
- Per-run logs: `results/phase16/<wave>/<run>/` ([results/phase16/](https://github.com/DisturbedCrow/cooldown-rl-phase1/tree/master/results/phase16/)): `config.json`, `eval.jsonl` (every 25 steps), `steps.jsonl` (every step), `loss.json` / `fm.json` (measurements). Phase 1.5 runs reused: [results/phase15/](https://github.com/DisturbedCrow/cooldown-rl-phase1/tree/master/results/phase15/).
- Decision log (every rule application, written by code): [results/phase16/decisions.jsonl](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/results/phase16/decisions.jsonl).
- Training code: [rl/grpo.py](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/rl/grpo.py) (Dr. GRPO), [sft/sft.py](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/sft/sft.py), [train/pretrain.py](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/train/pretrain.py); measurement: [analysis/measure/](https://github.com/DisturbedCrow/cooldown-rl-phase1/tree/master/analysis/measure/); queue: [`tools/p16_dispatch.py`](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/tools/p16_dispatch.py).
- Paper C tables: [analysis/phase16/PAPERC.md](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/phase16/PAPERC.md) ([analysis/phase16/paperc.py](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/phase16/paperc.py)); X1 runs [results/phase16/x1/](https://github.com/DisturbedCrow/cooldown-rl-phase1/tree/master/results/phase16/x1/), D runs [results/phase16/d/](https://github.com/DisturbedCrow/cooldown-rl-phase1/tree/master/results/phase16/d/), P3.1 A runs [results/phase16/c/](https://github.com/DisturbedCrow/cooldown-rl-phase1/tree/master/results/phase16/c/), P3.4 measurements [results/phase16/fm/](https://github.com/DisturbedCrow/cooldown-rl-phase1/tree/master/results/phase16/fm/) (`p16-fm-p34-*`), X1 pre-RL pass@64 [results/phase16/x1prerl/](https://github.com/DisturbedCrow/cooldown-rl-phase1/tree/master/results/phase16/x1prerl/).

## Pages

{`PAGE_LIST`}
