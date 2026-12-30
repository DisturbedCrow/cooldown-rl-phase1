# Phase 1.5 review pack — start here

*Built 2026-12-30 19:07 IST by [tools/build_review15.py](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/tools/build_review15.py) from the committed results of [github.com/DisturbedCrow/cooldown-rl-phase1](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/) (branch master). Checkpoints: [vivek008g/cooldown-rl-phase1-ckpts](https://huggingface.co/vivek008g/cooldown-rl-phase1-ckpts) (public). Every number on these pages comes from a committed log through a committed script; when a page and a generated table disagree, the table is right.*

## What this pack is for

A reviewer (human or model) should be able to decide from these pages alone whether Phase 1.5's conclusions follow from its data, and what to run next. The pages give every table the scripts produce, the figures, the pre-registration and every amendment verbatim, the decision log, the code that computes each number, a table of all 299 runs, and a page listing where the conclusion could be wrong.

## The question, in one paragraph

Does skipping the learning-rate cooldown at the end of pretraining make a base model easier to improve with RL afterwards (more plasticity), or does it only change where the model starts? A second question from the literature: does a cooled-down model forget more when it is fine-tuned? Track N is an 81M Llama pretrained on 1B tokens (six pretraining seeds). All arms branch from one stable run at 0.8B tokens: **A** = that run (no cooldown), **B** = a linear LR cooldown over the last 0.2B tokens, **C** = constant LR for those 0.2B tokens, **D** = the average of C's 20 snapshots, **E05–E50** = cooldown over the last 5–50% of the 0.2B tokens. RL is Dr. GRPO on synthetic arithmetic and sorting tasks; SFT is on solutions to the same tasks; forgetting is Δ val_fwe, the change in held-out FineWeb-Edu loss (nats). Track S repeats the core comparison on SmolLM2-135M (one pretraining seed).

## Current reading (18:41 IST, 2026-12-30; every run finished)

- **Verdict: NO-GO** for scaling, by the pre-registered Decision: gate G3 failed (2026-12-29 08:47). This is mechanical and no later analysis can change it.
- **Plasticity (the main question):** skipping the cooldown does not make RL easier at 81M. C − B and D − B final pass@1 are equivalent within ±0.02 on six seeds (R5); the arms converge by the 1,500-step cap (G4); the dose effect of the cooldown fraction runs mostly through pre-RL pass@1 (dose mediation, seed-stratified).
- **Forgetting:** G3's statistic (B − C at matched accuracy) showed no excess forgetting for B, but a methods review found it favours B by construction (page 6). At a **matched update norm**, B forgets more than C under SFT at every LR (sign test 24/24 seed × LR pairs positive) and under RL at every move size tried. The size grows with the move and is small next to B's lower held-out loss.

![Cooled-down B forgets more than constant-LR C once the move is matched](https://raw.githubusercontent.com/DisturbedCrow/cooldown-rl-phase1/master/analysis/phase15/fig/review/01_headline_matched_move.png)

*B − C forgetting (Δ val_fwe, held-out FineWeb-Edu loss) when both arms have moved the same distance in weight space, against that distance. Left: SFT at four LRs (interpolated on each run's 25-step eval grid, A29.1). Right: RL at three move sizes (A33.1 and A32.2 direct matches; A33.2 C interpolated between its 3e-5 and 1e-4 finals). The effect grows with the move under both methods.* Data: `results/phase15/robust/robust.json`. Script: [analysis/phase15/review_figs.py](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/phase15/review_figs.py).

| comparison | ‖Δθ‖ (B's or matched) | B − C Δ val_fwe at matched move | at matched steps / LR | at matched accuracy (G3) |
| --- | --- | --- | --- | --- |
| SFT, LR 3e-5 | 3.01–3.39 | +0.0011 ± 0.0005 (n 6, 6/6 > 0, one-sided p 0.002, Holm p 0.002; 95% CI [+0.0005, +0.0016]) | +0.0003 ± 0.0006 (n 6, 4/6 > 0, one-sided p 0.098; 95% CI [-0.0003, +0.0010]) | -0.0006 ± 0.0005 (n 6, 1/6 > 0, one-sided p 0.982; 95% CI [-0.0011, -0.0000]) |
| SFT, LR 1e-4 | 6.99–7.95 | +0.0054 ± 0.0007 (n 6, 6/6 > 0, one-sided p < 0.001, Holm p < 0.001; 95% CI [+0.0046, +0.0062]) | +0.0031 ± 0.0010 (n 6, 6/6 > 0, one-sided p < 0.001; 95% CI [+0.0020, +0.0041]) | +0.0016 ± 0.0023 (n 6, 5/6 > 0, one-sided p 0.071; 95% CI [-0.0008, +0.0040]) |
| SFT, LR 2e-4 | 12.84–15.39 | +0.0091 ± 0.0026 (n 6, 6/6 > 0, one-sided p < 0.001; 95% CI [+0.0063, +0.0118]) | +0.0056 ± 0.0043 (n 6, 5/6 > 0, one-sided p 0.012; 95% CI [+0.0011, +0.0101]) | -0.0008 ± 0.0050 (n 6, 2/6 > 0, one-sided p 0.637; 95% CI [-0.0059, +0.0044]) |
| SFT, LR 3e-4 | 18.42–22.08 | +0.0176 ± 0.0050 (n 6, 6/6 > 0, one-sided p < 0.001, Holm p < 0.001; 95% CI [+0.0123, +0.0229]) | +0.0196 ± 0.0105 (n 6, 6/6 > 0, one-sided p 0.003; 95% CI [+0.0086, +0.0306]) | -0.0047 ± 0.0096 (n 6, 1/6 > 0, one-sided p 0.857; 95% CI [-0.0148, +0.0054]) |
| RL, B 1e-5 vs C 7e-6 (A33.1) | 1.53–1.64 | +0.0005 ± 0.0003 (n 6, 6/6 > 0, one-sided p 0.002; 95% CI [+0.0003, +0.0008]) | — | — |
| RL, B 3e-5 vs C 2.6e-5 (A32.2) | 3.68–4.04 | +0.0030 ± 0.0005 (n 6, 6/6 > 0, one-sided p < 0.001; 95% CI [+0.0024, +0.0036]) | — | — |
| RL, B 1e-4 vs C at B's norm (A33.2) | 10.32–11.49 | +0.0123 ± 0.0113 (n 6, 5/6 > 0, one-sided p 0.023; 95% CI [+0.0004, +0.0242]) | — | — |
| RL, matched LR 1e-05 (not matched move) | — | — | +0.0001 ± 0.0004 (n 6, 5/6 > 0, one-sided p 0.201; 95% CI [-0.0002, +0.0005]) | — |
| RL, matched LR 3e-05 (not matched move) | — | — | +0.0022 ± 0.0010 (n 6, 6/6 > 0, one-sided p 0.001; 95% CI [+0.0012, +0.0033]) | — |
| RL, matched LR 1e-04 (not matched move) | — | — | +0.0099 ± 0.0111 (n 6, 5/6 > 0, one-sided p 0.040; 95% CI [-0.0017, +0.0216]) | — |

*B − C Δ val_fwe in nats, > 0 = the cooled-down B forgets more; mean ± sd over pretraining seeds, paired one-sided t (H1: B − C > 0). SFT values: [analysis/phase15/ROBUST.md](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/phase15/ROBUST.md); RL: same file, RL sections. Matched LR is not a matched move: at the same RL LR, C moves further than B (page 7).*

## Pages

- **1. Question, design, and how each number is measured** — [markdown on GitHub](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/docs/phase15/review/01_design_and_measures.md)
- **2. Pre-registration: rules, gates, wave designs (verbatim)** — [markdown on GitHub](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/docs/phase15/review/02_preregistration.md)
- **3. Amendments A1–A33 (verbatim)** — [markdown on GitHub](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/docs/phase15/review/03_amendments.md)
- **4a. Decision log (2026-12-29)** — [markdown on GitHub](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/docs/phase15/review/04a_decision_log.md)
- **4b. Decision log (2026-12-30)** — [markdown on GitHub](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/docs/phase15/review/04b_decision_log.md)
- **5. Verdict and the gates (G2–G6)** — [markdown on GitHub](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/docs/phase15/review/05_verdict_and_gates.md)
- **6. Forgetting at a matched move — SFT** — [markdown on GitHub](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/docs/phase15/review/06_sft_matched_move.md)
- **7. Forgetting at a matched move — RL** — [markdown on GitHub](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/docs/phase15/review/07_rl_matched_move.md)
- **8. Plasticity: saturation, equivalence, dose mediation** — [markdown on GitHub](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/docs/phase15/review/08_plasticity.md)
- **9. Off-policy (W5) and the same-direction probe** — [markdown on GitHub](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/docs/phase15/review/09_offpolicy_and_probe.md)
- **10. Second model family: Track S** — [markdown on GitHub](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/docs/phase15/review/10_track_s.md)
- **11. Noise, hardware, checkpoints and spend** — [markdown on GitHub](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/docs/phase15/review/11_noise_hub_spend.md)
- **12. Code: how each number is produced** — [markdown on GitHub](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/docs/phase15/review/12_code.md)
- **13. All SFT runs** — [markdown on GitHub](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/docs/phase15/review/13_runs_sft.md)
- **14a. All Phase 1.5 RL runs** — [markdown on GitHub](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/docs/phase15/review/14a_runs_rl_phase15.md)
- **14b. Phase 1 RL runs reused by Phase 1.5** — [markdown on GitHub](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/docs/phase15/review/14b_runs_rl_phase1.md)
- **15. Where the conclusion could be wrong, and checks not yet run** — [markdown on GitHub](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/docs/phase15/review/15_threats_and_open_checks.md)
- **16. Phase 2 design (written, not run)** — [markdown on GitHub](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/docs/phase15/review/16_phase2_design.md)

## How to check a number

1. Find it in a generated table (each page says which file it comes from).
2. The file's header names the script; the script names the result files it reads (`results/phase15/<wave>/<run>/` holds each run's `config.json`, `eval.jsonl` every 25 steps, `steps.jsonl` every step, and the measurement's `loss.json`).
3. Re-run the script (CPU, seconds): e.g. `python -m analysis.phase15.robust` rebuilds every forgetting table from the logs.
