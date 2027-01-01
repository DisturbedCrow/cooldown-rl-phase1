# Phase 1.6 review pack — Papers A and B (Part 1) and the 1.7B readiness (Part 2)

*Built 2027-01-01 14:46 IST by [`tools/build_review16.py`](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/tools/build_review16.py) from the committed results. Every number on these pages comes from a committed log through a committed script; when a page and a generated table disagree, the table is right. Paper C (Part 3) has its own pack.*

## What this pack is for

A reviewer (human or model) should be able to judge from these pages alone whether Phase 1.6's Part 1 readings follow from the data, whether the 1.7B matrix is ready, and what to run next. The author's readings may be wrong: the last page lists where, with the numbers to check.

## The project in one paragraph

Does the learning-rate cooldown at the end of pretraining change how a model forgets and learns under fine-tuning? Track N is an 81M Llama pretrained on 1B tokens (six pretraining seeds). All arms branch from one stable run at 0.8B tokens: **A** = that run (no cooldown), **B** = linear LR cooldown over the last 0.2B tokens, **C** = constant LR for those tokens, **D** = the average of C's snapshots, **E05–E50** = cooldown over the last 5–50%. RL is Dr. GRPO on synthetic arithmetic and sorting; SFT on solutions to the same tasks; forgetting is Δ `val_fwe` (change of held-out FineWeb-Edu loss, nats). Track S repeats parts on SmolLM2-135M. Phase 1.5 found B forgets more than C per unit move; Phase 1.6 Part 1 asks why (curvature, off-policy dose, shared directions, quantisation) before scaling to 1.7B.

## Part 1 items and their generated readings

- **P1.1** directional curvature at θ₀ against forgetting per move — page 6 (PREDICTOR.md).
- **P1.2 / P1.3** off-policy dose k and the zeroed-negative control — page 7. Pre-registered sign test (k ∈ {2, 4, 8}): 7/9 pairs, one-sided p = 0.090; with P1.2b's k = 16 (A42, no gate): 9/12, p = 0.073.
- **P1.4** same-direction probe — page 8 (the readings are quoted below).
- **P1.5** 4-bit quantisation — page 9.
- **Part 2** 1.7B readiness and the cost sheet — page 10; the human decision (a second GPU?) is open.

### P1.4 readings (PROBE16.md)

*From [analysis/phase16/PROBE16.md](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/phase16/PROBE16.md), section “Readings (PREREG P1.4)”.*


- sft3e-5|t=1: **does not hold**
- sft3e-5|t=2: **does not hold**
- sft1e-4|t=1: **does not hold**
- sft1e-4|t=2: **does not hold**
- rl3e-5|t=1: **does not hold**
- rl3e-5|t=2: **does not hold**

### P1.1: B / C curvature ratios per seed (PREDICTOR.md)

*From [analysis/phase16/PREDICTOR.md](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/phase16/PREDICTOR.md), section “Cooldown sharpens the fine-tuning directions more than the bulk? (B / C per seed)”.*


| seed | trace B/C | `λ_max` B/C | c(`g_SFT`) B/C | c(`g_RL`) B/C |
| --- | --- | --- | --- | --- |
| 0 | 1.336 | 1.157 | 1.042 | 1.952 |
| 1 | 1.354 | 1.225 | 0.789 | 1.833 |
| 2 | 1.325 | 1.147 | 0.637 | 0.765 |
| 3 | 1.340 | 1.215 | 1.380 | 1.196 |
| 4 | 1.353 | 1.239 | 1.898 | 2.107 |
| 5 | 1.325 | 1.301 | 1.385 | 1.345 |

![Forgetting against the pre-registered predictor P and against KL to the base model](https://raw.githubusercontent.com/DisturbedCrow/cooldown-rl-phase1/master/analysis/phase16/fig/01_central_forgetting_vs_P_and_KL.png)

*Left: Δ `val_fwe` vs P = ½ c(`g_alg`) ‖Δθ‖², c(g) measured at θ₀ before any fine-tuning (R10). Right: the same runs vs exact KL(π‖π₀). Marker = algorithm, colour = pretraining arm; open markers at the floor are runs with Δ ≤ 0 (excluded from the log fits, listed in PREDICTOR.md).* Data: `results/phase16/predictor/predictor.json`. Script: [analysis/phase16/figs.py](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/phase16/figs.py).

## Where everything is

- Repository: [github.com/DisturbedCrow/cooldown-rl-phase1](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/) (branch master, public). Checkpoints: [vivek008g/cooldown-rl-phase1-ckpts](https://huggingface.co/vivek008g/cooldown-rl-phase1-ckpts) (public; `runs/<run>/checkpoints/step_NNNNNN/`).
- Pre-registration and amendments: [configs/phase16/PREREG.md](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/configs/phase16/PREREG.md). Job definitions: [configs/phase16/jobs/](https://github.com/DisturbedCrow/cooldown-rl-phase1/tree/master/configs/phase16/jobs/).
- Generated report (every table): [docs/PHASE16.md](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/docs/PHASE16.md); per-item tables: [analysis/phase16/](https://github.com/DisturbedCrow/cooldown-rl-phase1/tree/master/analysis/phase16/).
- Per-run logs: `results/phase16/<wave>/<run>/` ([results/phase16/](https://github.com/DisturbedCrow/cooldown-rl-phase1/tree/master/results/phase16/)): `config.json`, `eval.jsonl` (every 25 steps), `steps.jsonl` (every step), `loss.json` / `fm.json` (measurements). Phase 1.5 runs reused: [results/phase15/](https://github.com/DisturbedCrow/cooldown-rl-phase1/tree/master/results/phase15/).
- Decision log (every rule application, written by code): [results/phase16/decisions.jsonl](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/results/phase16/decisions.jsonl).
- Training code: [rl/grpo.py](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/rl/grpo.py) (Dr. GRPO), [sft/sft.py](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/sft/sft.py), [train/pretrain.py](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/train/pretrain.py); measurement: [analysis/measure/](https://github.com/DisturbedCrow/cooldown-rl-phase1/tree/master/analysis/measure/); queue: [`tools/p16_dispatch.py`](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/tools/p16_dispatch.py).

## Pages

{`PAGE_LIST`}
