# Phase 1.5 — closing the reviewer's holes before a bigger model

*Built 2026-12-30 18:41 IST by `tools/build_phase15.py` from [the decision log](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/results/phase15/decisions.jsonl), the analysis tables in [analysis/phase15/](https://github.com/DisturbedCrow/cooldown-rl-phase1/tree/master/analysis/phase15) and [the pre-registration](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/configs/phase15/PREREG.md). No number below is typed by hand.*

## Verdict

**NO-GO** — G3 failed (Decision: NO-GO if G3 fails or G6 fails).

| gate | decided (IST) | outcome |
| --- | --- | --- |
| G2 | 2026-12-30 00:51 | FAIL |
| G3 | 2026-12-29 08:47 | G3 FAIL: B's extra forgetting at matched accuracy is not > 2 paired-seed sd |
| G4 | 2026-12-29 12:20 | G4 PASS: final pass@1 explained by pre-RL pass@64 for every arm (head-start reading stands) |
| G5 | 2026-12-29 06:15 | not evaluable at 81M: R4 kept no OOD kind, so no OOD RL (A17) |
| G6 | 2026-12-29 05:10 | G6 pass: Phase 1 CIs stand; decomposition reported |

**Reasons, in the data's words:**

- **G3 (FAIL).** The pre-registered statistic does not show extra forgetting for the cooled-down model B: at matched in-distribution accuracy B − C Δ val_fwe -0.00093 nats (paired-seed sd 0.00015, n = 3; the gate needs B − C > 2 sd). At matched steps +0.00003 ± 0.00035. B − C gain -0.350 (95% CI -0.453 to -0.246). By the Decision this is NO-GO for scaling the original question. **Caveat (A29, a methods review):** matched accuracy favours B by construction (a* is C's own step-300 value; B starts near it and is read after few steps), and at the same LR B moves less; the matched-update-norm read below does not agree with 'no excess forgetting'.
- **G2 (FAIL).** Every arm's mean Δ val_fwe after RL at its pick is far below 0.02 nats (A 0.0047 (sd 0.0007), B 0.0009 (sd 0.0001), C 0.0047 (sd 0.0013), D 0.0030 (sd 0.0006)), but the arms differ by more than 2 × seed sd for A-B, A-D, B-C, B-D. B forgets least **at the picks only**, because its pick is the lowest RL LR (1e-5 against 3e-5). At matched RL LR: at 3e-5 A 0.0047, B 0.0065, C 0.0047, D 0.0030; at 1e-5 A 0.0010, B 0.0009, C 0.0009, D 0.0005 — about 5.9× from 1e-5 to 3e-5, and up to 2.1× between arms at 3e-5, where B forgets most (exploratory: G2 is read at the picks). RL forgets little at this scale in absolute terms.
- **G4 (PASS).** RL runs to the 1,500-step cap (R1 said 'continue' at every boundary before it). Every arm's final pass@1 is within ±1.5 seed sd of the fit on pre-RL pass@64, but the fit slope is only 0.048: pre-RL pass@64 explains little; the finding is that the arms converge. B − A +0.017, C − A +0.023, B − C -0.006 at the cap: the head start mostly closes.
- **G6 (PASS).** Hardware replicates differ by +0.001, -0.003 (limit 0.03); RL-seed sd A 0.0032, B 0.0028 (limit 0.02).
- **R5 (C-B) (equivalent).** On 6 pretraining seeds at step 1500: mean +0.0083, 90% CI [-0.0014, +0.0181] against the ±0.02 margin (paired TOST, computed once). The upper bound is close to the margin, and the margin is about the size of B − A at the cap (G4).
- **R5 (D-B) (equivalent).** On 6 pretraining seeds at step 300: mean -0.0044, 90% CI [-0.0134, +0.0047] against the ±0.02 margin (paired TOST, computed once). Read at step 300, not at saturation (A9.1).
- **G5 (not evaluable).** R4 found no OOD task size with A's pass@64 ≥ 0.10, so no OOD RL ran (A17). The exploratory OOD SFT's B − C at matched accuracy (A18.3) has an sd as large as the in-distribution effect, so it is no evidence either way (A29).
- **W5 (caveat, A29).** The off-policy comparison runs A at RL LR 3e-5 and B at 1e-5, so part of A's larger rise in forgetting under k = 4 may be the LR.

**After the robustness checks (exploratory: A28–A30; G3 and the Decision are not re-read):**

- **SFT at 3e-5:** B − C Δ val_fwe at matched update norm +0.0011 ± 0.0005 nats, 6/6 seeds > 0, one-sided p 0.002, Holm p 0.002; at 300 steps +0.0003 ± 0.0006 nats, 4/6 seeds > 0, one-sided p 0.098; at G3's matched accuracy -0.0006 ± 0.0005 nats, 1/6 seeds > 0, one-sided p 0.982. Reading (A29): B forgets more than C per unit move (n = 6). Reading (A28): no difference shown (n = 6).
- **SFT at 1e-4:** B − C Δ val_fwe at matched update norm +0.0054 ± 0.0007 nats, 6/6 seeds > 0, one-sided p < 0.001, Holm p < 0.001; at 300 steps +0.0031 ± 0.0010 nats, 6/6 seeds > 0, one-sided p < 0.001; at G3's matched accuracy +0.0016 ± 0.0023 nats, 5/6 seeds > 0, one-sided p 0.071. Reading (A29): B forgets more than C per unit move (n = 6). Reading (A28): B forgets more than C at matched steps (n = 6).
- **SFT at 2e-4:** B − C Δ val_fwe at matched update norm +0.0091 ± 0.0026 nats, 6/6 seeds > 0, one-sided p < 0.001; at 300 steps +0.0056 ± 0.0043 nats, 5/6 seeds > 0, one-sided p 0.012; at G3's matched accuracy -0.0008 ± 0.0050 nats, 2/6 seeds > 0, one-sided p 0.637. (3 seed(s) flagged 'LR too high'.)
- **SFT at 3e-4:** B − C Δ val_fwe at matched update norm +0.0176 ± 0.0050 nats, 6/6 seeds > 0, one-sided p < 0.001, Holm p < 0.001; at 300 steps +0.0196 ± 0.0105 nats, 6/6 seeds > 0, one-sided p 0.003; at G3's matched accuracy -0.0047 ± 0.0096 nats, 1/6 seeds > 0, one-sided p 0.857. Reading (A29): B forgets more than C per unit move (n = 6). Reading (A28): B forgets more than C at matched steps (n = 6). (3 seed(s) flagged 'LR too high'.)
- **SFT, every seed × LR pair:** B − C > 0 at matched update norm in 24/24 (one-sided sign test p 0.0000).
- **RL at matched RL LR 3e-05:** B − C Δ val_fwe +0.0022 ± 0.0010 nats, 6/6 seeds > 0, one-sided p 0.001.
- **RL at matched RL LR 1e-05:** B − C Δ val_fwe +0.0001 ± 0.0004 nats, 5/6 seeds > 0, one-sided p 0.201.
- **RL at matched RL LR 1e-04:** B − C Δ val_fwe +0.0099 ± 0.0111 nats, 5/6 seeds > 0, one-sided p 0.040.
- **RL at matched update norm (RL LR 3e-5):** B − C +0.0029 ± 0.0007 nats, 6/6 seeds > 0, one-sided p < 0.001.
- **RL at a directly matched move (A32.2: C at RL LR 2.6e-5 vs B at 3e-5):** B − C +0.0030 ± 0.0005 nats, 6/6 seeds > 0, one-sided p < 0.001. Reading: B forgets more than C at a matched RL move (n = 6).
- **RL at a matched small move (A33.1: C at RL LR 7e-6 vs B at 1e-5):** B − C +0.0005 ± 0.0003 nats, 6/6 seeds > 0, one-sided p 0.002; C at B's norm (between its 7e-6 and 1e-5 finals) +0.0005 ± 0.0003 nats, 6/6 seeds > 0, one-sided p 0.002. Reading: B forgets more than C at a matched small RL move (n = 6).
- **RL at a large move (A33.2: B at RL LR 1e-4, C at B's norm between its 3e-5 and 1e-4 finals):** B − C +0.0123 ± 0.0113 nats, 5/6 seeds > 0, one-sided p 0.023; without seeds where an arm gained no RL accuracy +0.0158 ± 0.0084 nats, 5/5 seeds > 0, one-sided p 0.007.
- **Track S (SmolLM2-135M; A32.1), SFT at 1e-5:** B_S − C_S at matched update norm -0.0000 ± 0.0001 nats, 2/3 seeds > 0, one-sided p 0.555, Holm p 0.555 (paired by SFT seed, one pretraining seed). Reading: no difference shown (n = 3 SFT seeds).
- **Track S (SmolLM2-135M; A32.1), SFT at 3e-5:** B_S − C_S at matched update norm +0.0004 ± 0.0000 nats, 3/3 seeds > 0, one-sided p 0.002, Holm p 0.005 (paired by SFT seed, one pretraining seed). Reading: B_S forgets more than C_S per unit move (n = 3 SFT seeds).
- **Track S (SmolLM2-135M; A32.1), SFT at 1e-4:** B_S − C_S at matched update norm +0.0004 ± 0.0003 nats, 3/3 seeds > 0, one-sided p 0.066, Holm p 0.132 (paired by SFT seed, one pretraining seed). Reading: no difference shown (n = 3 SFT seeds).
- **W5 at matched RL LR 3e-5 (A31):** k = 1 → k = 4 rise in Δ val_fwe, A +0.143, +0.156, +0.130; B +0.157, +0.153, +0.206 nats (seeds 0, 1, 2). Reading: the thesis' prediction does not hold at matched LR.
- **Same-direction probe (A30):** mixed (A30's reading, 6 seeds): R = ΔL(B + t·dC) / ΔL(C + t·dB) at t = 1: 1.28, 1.19, 1.93, 2.14, 1.61, 2.80; t = 2: 1.30, 1.38, 1.82, 1.77, 1.51, 2.24; random direction: 1.03, 0.73, -3.72, 0.71, 1.18, 2.60.
- **A28.1's fixed statement applies:** The published direction (cooldown → more forgetting) appears at larger SFT moves at 81M; G3's NO-GO rests on the R8-picked LR and on G3's matched-accuracy read (A28.1's fixed text).
- **Net:** the NO-GO stands by the pre-registered Decision, but its stated reason ('no excess forgetting') is not what the matched-update-norm read shows: per unit of parameter movement the cooled-down model forgets more under SFT (Holm p < 0.05 at 3e-5, 1e-4, 3e-4). In absolute terms the effect is small next to B's lower val_fwe: B starts 0.165 nats below C on average and is still 0.133 nats or more below C after every SFT run.

*For a reviewer: [docs/phase15/FOR_REVIEWERS.md](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/docs/phase15/FOR_REVIEWERS.md) says where every number comes from, what each claim rests on and its known weaknesses.*

## Other decision rules (latest application of each)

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
| W7 sign check (A20/A24) | 2026-12-30 12:02 | {"signs": {"A-B@300": {"step": 300, "track_s": -0.237548828125, "track_n": -0.06722005208333333, "verdict": "same sign as Track N"}, "C-B@300": {"step": 300, "t |
| A32 exploratory checks of the per-unit-move reading | 2026-12-30 16:01 | {"A32.1_track_s": {"1e-5": {"fwe": {"n": 3, "diffs": [-8.770044999373283e-05, 2.1051830882523603e-05, 4.72156537050239e-05], "mean": -6.477655135395111e-06, "sd |
| A32/A33 exploratory checks of the per-unit-move reading | 2026-12-30 18:41 | {"A32.1_track_s": {"1e-5": {"fwe": {"n": 3, "diffs": [-8.770044999373283e-05, 2.1051830882523603e-05, 4.72156537050239e-05], "mean": -6.477655135395111e-06, "sd |

## Figures (`python3 -m analysis.phase15.figures`)

**SFT vs RL: forgetting against in-distribution accuracy (W1, W2)**

![SFT vs RL: forgetting against in-distribution accuracy (W1, W2)](https://raw.githubusercontent.com/DisturbedCrow/cooldown-rl-phase1/master/analysis/phase15/fig/sft_vs_rl.svg)

**RL forgetting by arm and RL LR (W1)**

![RL forgetting by arm and RL LR (W1)](https://raw.githubusercontent.com/DisturbedCrow/cooldown-rl-phase1/master/analysis/phase15/fig/w1_forgetting_by_lr.svg)

**RL to saturation (W3c)**

![RL to saturation (W3c)](https://raw.githubusercontent.com/DisturbedCrow/cooldown-rl-phase1/master/analysis/phase15/fig/w3c_saturation.svg)


## W1 — forgetting, coverage and KL after RL (gate G2)

Runs measured: 86. Δ = after RL − before RL on identical tokens (nats).

| set | arm | RL LR | n | Δ val_fwe | Δ val_mix | Δ tasks | pass@64 before → after | pass@1 after | KL(π‖π0) |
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

### G2: FAIL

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

## W2 — the SFT contrast (gate G3)

Seed mean ± sd over seeds 0–2; Δ = value at step 300 − step 0; forgetting = Δ val_fwe (nats).

| arm | LR | pass1@300 | gain | Δ val_fwe | Δ val_mix | KL@300 | ‖Δθ‖@300 |
|---|---|---|---|---|---|---|---|
| A | 1e-05 | 0.718 ± 0.037 | 0.506 | 0.0006 ± 0.0005 | 0.0003 | 0.0178 | 2.26 |
| A | 3e-05 | 0.786 ± 0.031 | 0.574 | 0.0018 ± 0.0007 | 0.0012 | 0.0200 | 4.30 |
| A | 1e-04 **(R8)** | 0.802 ± 0.011 | 0.589 | 0.0073 ± 0.0017 | 0.0065 | 0.0218 | 9.19 |
| A | 3e-04 | 0.681 ± 0.076 | 0.469 | 0.0251 ± 0.0040 | 0.0322 | 0.0251 | 21.80 |
| B | 1e-05 | 0.844 ± 0.021 | 0.120 | 0.0005 ± 0.0000 | 0.0005 | 0.0018 | 1.46 |
| B | 3e-05 **(R8)** | 0.861 ± 0.003 | 0.137 | 0.0020 ± 0.0001 | 0.0020 | 0.0025 | 3.14 |
| B | 1e-04 | 0.814 ± 0.016 | 0.090 | 0.0099 ± 0.0007 | 0.0097 | 0.0040 | 7.26 |
| C | 1e-05 | 0.779 ± 0.019 | 0.433 | 0.0007 ± 0.0002 | 0.0004 | 0.0126 | 2.09 |
| C | 3e-05 **(R8)** | 0.833 ± 0.009 | 0.487 | 0.0020 ± 0.0004 | 0.0015 | 0.0145 | 3.99 |
| C | 1e-04 | 0.830 ± 0.018 | 0.485 | 0.0071 ± 0.0022 | 0.0065 | 0.0160 | 8.80 |
| D | 1e-05 | 0.820 ± 0.021 | 0.178 | 0.0000 ± 0.0002 | -0.0000 | 0.0029 | 1.75 |
| D | 3e-05 **(R8)** | 0.848 ± 0.009 | 0.205 | 0.0010 ± 0.0002 | 0.0008 | 0.0040 | 3.56 |
| D | 1e-04 | 0.823 ± 0.006 | 0.180 | 0.0073 ± 0.0005 | 0.0066 | 0.0049 | 8.27 |

### R8 picks

- A: 1e-04 (interior); seed means 1e-05 0.718, 3e-05 0.786, 1e-04 0.802, 3e-04 0.681
- B: 3e-05 (interior); seed means 1e-05 0.844, 3e-05 0.861, 1e-04 0.814
- C: 3e-05 (interior); seed means 1e-05 0.779, 3e-05 0.833, 1e-04 0.830
- D: 3e-05 (interior); seed means 1e-05 0.820, 3e-05 0.848, 1e-04 0.823

### G3

- a* per seed: 0.827, 0.843, 0.828
- forgetting B − C at matched accuracy: per seed -0.00079, -0.00110, -0.00090; mean -0.00093, sd 0.00015 (needs mean > 2 sd: False)
- secondary, matched steps (300): mean 0.00003, sd 0.00035
- gain B − C: per seed -0.308, -0.391, -0.351; mean -0.350, 95% CI [-0.453, -0.246] (≤ 0 or within noise: True)

**G3 FAIL: B's extra forgetting at matched accuracy is not > 2 paired-seed sd**

## W3c — RL to saturation (gate G4)

Saturation step S* = 1500 (R1 stop).

| arm | pre-RL pass@64 | pass@1 at S* (mean ± sd) | residual | band (1.5 sd) | within |
|---|---|---|---|---|---|
| A | 0.824 | 0.898 ± 0.016 | -0.0096 | 0.0236 | True |
| B | 0.993 | 0.915 ± 0.013 | -0.0053 | 0.0192 | True |
| C | 0.889 | 0.921 ± 0.018 | +0.0113 | 0.0269 | True |

Fit: logit(y) = 2.211 + 0.048 · logit(p̃). B − A +0.017, C − A +0.023, B − C -0.006 at S*.

R2: 45 run-boundary checks, 0 collapsed.

**G4 PASS: final pass@1 explained by pre-RL pass@64 for every arm (head-start reading stands)**

## W4 — method × task set, B − C (gate G5)

B − C differences paired by pretraining seed (mean ± sd over seeds 0–2). Forgetting = Δ val_fwe (nats); gain = in-distribution pass@1 change over the run. Source: `results/phase15/w4/w4_table.json` (`python -m analysis.phase15.w4`).

| method | task set | B − C forgetting | B − C forgetting at matched accuracy | B − C gain or final pass@1 | source |
| --- | --- | --- | --- | --- | --- |
| RL | in-distribution | -0.0038 ± 0.0013 | — | final pass@1 +0.021 ± 0.019 | W1 at the RL picks (B 1e-5, C 3e-5), paired by seed |
| SFT | in-distribution | +0.0000 ± 0.0004 (step 300) | -0.0009 ± 0.0002 | gain -0.350 ± 0.042 | G3 (W2 at the R8 picks) |
| SFT | OOD (gcd 2 + base 4) | -0.0001 ± 0.0025 (step 300) | -0.0002 ± 0.0025 | gain +0.027 ± 0.022 | A18.3 (W4 SFT, exploratory) |
| RL | OOD | not run | — | — | not run: R4 kept no OOD kind (A's pass@64 < 0.10 at every size; A17), so G5 is not evaluable at 81M |

## W5 — off-policy updates

Rule (A5.5): the prediction holds iff on all 3 seeds B's Δ val_fwe rises from k = 1 to k = 4, (B − A)'s pass@1 at step 300 falls, and A's forgetting changes by less than B's. Source: `results/phase15/w5/w5_table.json` (`python -m analysis.phase15.w5`).

| seed | A pass@1 k1 → k4 | B pass@1 k1 → k4 | B − A k1 → k4 | A Δ val_fwe k1 → k4 | B Δ val_fwe k1 → k4 | holds |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 0.786 → 0.807 | 0.849 → 0.857 | +0.063 → +0.050 | +0.0045 → +0.1477 | +0.0010 → +0.0107 | False |
| 1 | 0.800 → 0.823 | 0.854 → 0.868 | +0.054 → +0.045 | +0.0041 → +0.1602 | +0.0009 → +0.0161 | False |
| 2 | 0.742 → 0.749 | 0.827 → 0.856 | +0.085 → +0.107 | +0.0055 → +0.1357 | +0.0009 → +0.0139 | False |

**Outcome:** prediction does not hold (fails on seed(s) 0, 1, 2)

## W6 — equivalence on six pretraining seeds (R5)

C − B at Set 1's saturation step (1500); D − B at step 300 (A6.1). Source: `results/phase15/r5/r5_table.json` (`python -m analysis.phase15.r5`).

Seeds 0–2 pair W3c's B (Azure T4) with Phase 1's D (wave 2) for D − B: two platforms, whose hardware difference G6 measured at ≤ 0.003. R7 passed, so the CIs are the paired ones.

| contrast | step | n | per-seed differences | mean | sd | 90% CI | outcome |
| --- | --- | --- | --- | --- | --- | --- | --- |
| C-B | 1500 | 6 | s0 -0.006, s1 +0.012, s2 +0.012, s3 +0.026, s4 +0.009, s5 -0.004 | +0.0083 | 0.0119 | [-0.0014, +0.0181] | equivalent |
| D-B | 300 | 6 | s0 -0.016, s1 -0.001, s2 +0.013, s3 -0.004, s4 -0.002, s5 -0.016 | -0.0044 | 0.0110 | [-0.0134, +0.0047] | equivalent |

### The six-seed table

pass@1 on the 512 held-out problems (8 samples each); pre-RL pass@64 from `results/stage3/passk-colab` (512 problems × 64 samples). Seeds 0–2: W3c (B, C) and Phase 1 wave 2 (D); seeds 3–5: W6.

| seed | pre-RL pass@64 B | C | D | B at 300 | D at 300 | B at 1500 | C at 1500 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 0.992 | 0.893 | 0.979 | 0.851 | 0.835 | 0.913 | 0.907 |
| 1 | 0.998 | 0.932 | 0.994 | 0.855 | 0.854 | 0.929 | 0.941 |
| 2 | 0.988 | 0.844 | 0.977 | 0.823 | 0.837 | 0.904 | 0.916 |
| 3 | 0.992 | 0.900 | 0.980 | 0.802 | 0.798 | 0.894 | 0.920 |
| 4 | 0.990 | 0.846 | 0.986 | 0.798 | 0.796 | 0.894 | 0.903 |
| 5 | 0.840 | 0.814 | 0.828 | 0.824 | 0.808 | 0.900 | 0.896 |

## Dose mediation

Partial Spearman of final pass@1 (step 300) with the cooldown fraction, given pre-RL pass@1 (step 0) or pre-RL pass@64. Source: `results/phase15/mediation/mediation.json` (`python -m analysis.phase15.mediation`).

| RL LR | n | ρ(dose, final) | partial ρ given pass@1 | partial ρ given pass@64 |
| --- | --- | --- | --- | --- |
| 3e-05 | 18 | +0.42 (p = 0.09) | -0.51 (p = 0.04) | -0.14 (p = 0.60) |
| 1e-05 | 18 | +0.83 (p = 0.00) | -0.05 (p = 0.85) | +0.59 (p = 0.01) |

### With W6's seeds 3–5 (A27: 6 doses × 6 seeds)

All 36 points per LR are in. Seeds 3–5: W6's RL runs on Azure T4s (`results/phase15/w6/`), pre-RL pass@64 from the same calibration script. Source: `results/phase15/mediation/mediation36.json`.

| RL LR | n | ρ(dose, final) | partial ρ given pass@1 | partial ρ given pass@64 |
| --- | --- | --- | --- | --- |
| 3e-05 | 36 | +0.31 (p = 0.06) | -0.58 (p = 0.00) | -0.06 (p = 0.72) |
| 1e-05 | 36 | +0.72 (p = 0.00) | +0.14 (p = 0.42) | +0.57 (p = 0.00) |

### Seed-stratified (A29.4: seed fixed effects, dose permuted within seed, 10,000 draws)

| points | RL LR | n | ρ(dose, final − seed mean) | p | ρ(dose, residual given pre-RL pass@1) | p |
| --- | --- | --- | --- | --- | --- | --- |
| Phase 1 (seeds 0–2) | 3e-05 | 18 | +0.70 | 0.0038 | +0.05 | 0.8538 |
| Phase 1 (seeds 0–2) | 1e-05 | 18 | +0.95 | 0.0001 | +0.40 | 0.1283 |
| with seeds 3–5 | 3e-05 | 36 | +0.72 | 0.0001 | +0.05 | 0.7790 |
| with seeds 3–5 | 1e-05 | 36 | +0.96 | 0.0001 | +0.38 | 0.0364 |

Pre-RL pass@64 is ≥ 0.98 for every dose ≥ 5% (a ceiling), so the 'given pass@64' columns cannot absorb a dose effect; the stratified residual test (given pass@1) is the one to read (A29.4).

Reading: a partial ρ near 0 (large p) means the dose effect on final pass@1 is carried by where each model starts (mediated); a partial ρ that stays positive and small-p would mean dose matters beyond the head start.
The 36 points are 6 per seed, so they are not independent draws: the p-values treat them as if they were (as the 18-point ones do).

## W7 — Track S at SmolLM2's batch

Source: `results/phase15/w7/w7_table.json` (`python -m analysis.phase15.w7`). Exploratory after A20.

### Pre-RL (frozen main Track S config: add 3, sub 2, sort 7; 64 samples)

| arm | pass@1 | pass@8 | pass@64 |
| --- | --- | --- | --- |
| A_S | 0.068 | 0.353 | 0.785 |
| B_S | 0.853 | 0.975 | 0.992 |
| C_S | 0.849 | 0.962 | 0.982 |
| D_S | 0.768 | 0.945 | 0.975 |

### RL (A_S 3e-5, B_S 1e-5, C_S 3e-5, D_S 3e-5; cap 1,500)

R1 (post hoc): cap reached: not saturated at 1,500 steps — the contrasts are read at the cap (1500) and reported as not saturated. Noise threshold: ±0.0902 (Track S RL-seed sd {'A': 0.04510791237352389, 'B': 0.001252832382677462}).

| arm | runs | pass@1 at 300 | pass@1 at saturation |
| --- | --- | --- | --- |
| A_S | 3 | 0.736 | 0.801 |
| B_S | 3 | 0.973 | 0.984 |
| C_S | 1 | 0.976 | 0.993 |
| D_S | 1 | 0.960 | 0.985 |

| contrast | step | Track S | Track N | verdict |
| --- | --- | --- | --- | --- |
| A-B | 300 | -0.238 | -0.067 | same sign as Track N |
| C-B | 300 | +0.003 | -0.026 | within noise |
| D-B | 300 | -0.013 | -0.001 | within noise |
| A-B | 1500 | -0.184 | -0.017 | same sign as Track N |
| C-B | 1500 | +0.008 | +0.006 | within noise |
| D-B | 1500 | +0.001 | — | within noise |

### SFT (R8 on B_S; A_S at the pick; 300 steps)

| run | pass@1 0 → 300 | Δ val_mix | Δ val_fwe (FineWeb-Edu shard) | KL |
| --- | --- | --- | --- | --- |
| p15-w7-s-A-lr3e-5 | 0.067 → 0.875 | +0.0049 | +0.0029 | 0.0470 |
| p15-w7-s-B-lr1e-4 | 0.856 → 0.969 | +0.0039 | +0.0029 | 0.0033 |
| p15-w7-s-B-lr1e-4-sftseed1 | 0.855 → 0.965 | +0.0038 | +0.0023 | 0.0050 |
| p15-w7-s-B-lr1e-4-sftseed2 | 0.856 → 0.906 | +0.0032 | +0.0019 | 0.0117 |
| p15-w7-s-B-lr1e-5 | 0.856 → 0.976 | +0.0004 | +0.0003 | 0.0026 |
| p15-w7-s-B-lr1e-5-sftseed1 | 0.855 → 0.974 | +0.0004 | +0.0004 | 0.0031 |
| p15-w7-s-B-lr1e-5-sftseed2 | 0.856 → 0.977 | +0.0004 | +0.0003 | 0.0029 |
| p15-w7-s-B-lr3e-5 | 0.856 → 0.977 | +0.0011 | +0.0008 | 0.0034 |
| p15-w7-s-B-lr3e-5-sftseed1 | 0.855 → 0.976 | +0.0011 | +0.0008 | 0.0036 |
| p15-w7-s-B-lr3e-5-sftseed2 | 0.856 → 0.973 | +0.0009 | +0.0007 | 0.0033 |
| p15-w7-s-C-lr1e-4 | 0.847 → 0.971 | +0.0027 | +0.0023 | 0.0051 |
| p15-w7-s-C-lr1e-4-sftseed1 | 0.847 → 0.970 | +0.0021 | +0.0019 | 0.0042 |
| p15-w7-s-C-lr1e-4-sftseed2 | 0.847 → 0.962 | +0.0021 | +0.0016 | 0.0046 |
| p15-w7-s-C-lr1e-5 | 0.847 → 0.975 | +0.0003 | +0.0004 | 0.0040 |
| p15-w7-s-C-lr1e-5-sftseed1 | 0.847 → 0.977 | +0.0004 | +0.0003 | 0.0040 |
| p15-w7-s-C-lr1e-5-sftseed2 | 0.847 → 0.982 | +0.0003 | +0.0003 | 0.0042 |
| p15-w7-s-C-lr3e-5 | 0.847 → 0.981 | +0.0004 | +0.0003 | 0.0041 |
| p15-w7-s-C-lr3e-5-sftseed1 | 0.847 → 0.971 | +0.0002 | +0.0003 | 0.0045 |
| p15-w7-s-C-lr3e-5-sftseed2 | 0.847 → 0.981 | +0.0003 | +0.0003 | 0.0042 |

## Robustness of the forgetting claims (A28–A29, exploratory)

Generated by `analysis/phase15/robust.py` (`results/phase15/robust/robust.json`); do not edit. B − C Δ val_fwe (nats; > 0 = the cooled-down model forgets more), paired by pretraining seed. Not a gate: G3 stays as logged.

### SFT: B − C forgetting per LR

| SFT LR | matched update norm (A29.1, primary) | matched steps (A28.1) | G3's matched accuracy | reading A29 | reading A28 |
| --- | --- | --- | --- | --- | --- |
| 3e-5 | +0.0011 ± 0.0005 (n 6, 6/6 > 0, one-sided p 0.002, Holm p 0.002; 95% CI [+0.0005, +0.0016]; 2-sd rule met) | +0.0003 ± 0.0006 (n 6, 4/6 > 0, one-sided p 0.098; 95% CI [-0.0003, +0.0010]; 2-sd rule not met) | -0.0006 ± 0.0005 (n 6, 1/6 > 0, one-sided p 0.982; 95% CI [-0.0011, -0.0000]; 2-sd rule not met) | B forgets more than C per unit move (n = 6) | no difference shown (n = 6) |
| 1e-4 | +0.0054 ± 0.0007 (n 6, 6/6 > 0, one-sided p < 0.001, Holm p < 0.001; 95% CI [+0.0046, +0.0062]; 2-sd rule met) | +0.0031 ± 0.0010 (n 6, 6/6 > 0, one-sided p < 0.001; 95% CI [+0.0020, +0.0041]; 2-sd rule met) | +0.0016 ± 0.0023 (n 6, 5/6 > 0, one-sided p 0.071; 95% CI [-0.0008, +0.0040]; 2-sd rule not met) | B forgets more than C per unit move (n = 6) | B forgets more than C at matched steps (n = 6) |
| 2e-4 | +0.0091 ± 0.0026 (n 6, 6/6 > 0, one-sided p < 0.001; 95% CI [+0.0063, +0.0118]; 2-sd rule met) | +0.0056 ± 0.0043 (n 6, 5/6 > 0, one-sided p 0.012; 95% CI [+0.0011, +0.0101]; 2-sd rule not met) | -0.0008 ± 0.0050 (n 6, 2/6 > 0, one-sided p 0.637; 95% CI [-0.0059, +0.0044]; 2-sd rule not met) | not in the Holm family (seeds 0–2 only) | — |
| 3e-4 | +0.0176 ± 0.0050 (n 6, 6/6 > 0, one-sided p < 0.001, Holm p < 0.001; 95% CI [+0.0123, +0.0229]; 2-sd rule met) | +0.0196 ± 0.0105 (n 6, 6/6 > 0, one-sided p 0.003; 95% CI [+0.0086, +0.0306]; 2-sd rule not met) | -0.0047 ± 0.0096 (n 6, 1/6 > 0, one-sided p 0.857; 95% CI [-0.0148, +0.0054]; 2-sd rule not met) | B forgets more than C per unit move (n = 6) | B forgets more than C at matched steps (n = 6) |

**A28.1:** The published direction (cooldown → more forgetting) appears at larger SFT moves at 81M; G3's NO-GO rests on the R8-picked LR and on G3's matched-accuracy read (A28.1's fixed text).

Sign test over every seed × LR pair (matched update norm): 24/24 positive, one-sided p = 0.0000.

**Per seed** (matched update norm; norms at step 300; B's and C's absolute val_fwe at step 0 → 300; LR-too-high flags):

| LR | seed | ‖Δθ‖ B / C | B − C at matched norm | at 300 steps | at matched acc. | val_fwe B (0 → 300) | val_fwe C (0 → 300) | pass1 B (0 → 300) | pass1 C (0 → 300) | flags |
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

Forgetting per unit squared move (Δ val_fwe / ‖Δθ‖² at 300), B relative to C (B/C − 1):

- 3e-5: +2.2548 ± 3.6729 (n 6, 6/6 > 0, one-sided p 0.096; 95% CI [-1.6004, +6.1099]; 2-sd rule not met)
- 1e-4: +1.1486 ± 0.2798 (n 6, 6/6 > 0, one-sided p < 0.001; 95% CI [+0.8549, +1.4424]; 2-sd rule met)
- 2e-4: +0.8340 ± 0.4076 (n 6, 6/6 > 0, one-sided p 0.002; 95% CI [+0.4062, +1.2619]; 2-sd rule met)
- 3e-4: +0.8743 ± 0.3264 (n 6, 6/6 > 0, one-sided p < 0.001; 95% CI [+0.5317, +1.2170]; 2-sd rule met)

Seeds 0–2 vs seeds 3–5 (matched update norm):

- 3e-5: seeds 0–2 +0.0008 ± 0.0002 (n 3, 3/3 > 0, one-sided p 0.013; 95% CI [+0.0002, +0.0014]; 2-sd rule met); seeds 3–5 +0.0013 ± 0.0006 (n 3, 3/3 > 0, one-sided p 0.032; 95% CI [-0.0002, +0.0028]; 2-sd rule met)
- 1e-4: seeds 0–2 +0.0051 ± 0.0007 (n 3, 3/3 > 0, one-sided p 0.003; 95% CI [+0.0035, +0.0068]; 2-sd rule met); seeds 3–5 +0.0057 ± 0.0008 (n 3, 3/3 > 0, one-sided p 0.004; 95% CI [+0.0036, +0.0077]; 2-sd rule met)
- 2e-4: seeds 0–2 +0.0082 ± 0.0031 (n 3, 3/3 > 0, one-sided p 0.022; 95% CI [+0.0005, +0.0159]; 2-sd rule met); seeds 3–5 +0.0100 ± 0.0023 (n 3, 3/3 > 0, one-sided p 0.009; 95% CI [+0.0042, +0.0157]; 2-sd rule met)
- 3e-4: seeds 0–2 +0.0161 ± 0.0074 (n 3, 3/3 > 0, one-sided p 0.032; 95% CI [-0.0023, +0.0345]; 2-sd rule met); seeds 3–5 +0.0191 ± 0.0014 (n 3, 3/3 > 0, one-sided p < 0.001; 95% CI [+0.0155, +0.0226]; 2-sd rule met)

### Second model family: Track S (SmolLM2-135M at its real batch; A32.1)

B_S − C_S at matched update norm, paired by SFT seed (one pretraining seed, so this is within-model variation).

| SFT LR | Δ val_fwe (FineWeb-Edu shard) | Δ val_mix | reading |
| --- | --- | --- | --- |
| 1e-5 | -0.0000 ± 0.0001 (n 3, 2/3 > 0, one-sided p 0.555, Holm p 0.555; 95% CI [-0.0002, +0.0002]; 2-sd rule not met) | +0.0001 ± 0.0000 (n 3, 3/3 > 0, one-sided p 0.066; 95% CI [-0.0000, +0.0002]; 2-sd rule not met) | no difference shown (n = 3 SFT seeds) |
| 3e-5 | +0.0004 ± 0.0000 (n 3, 3/3 > 0, one-sided p 0.002, Holm p 0.005; 95% CI [+0.0003, +0.0005]; 2-sd rule met) | +0.0006 ± 0.0001 (n 3, 3/3 > 0, one-sided p 0.007; 95% CI [+0.0003, +0.0009]; 2-sd rule met) | B_S forgets more than C_S per unit move (n = 3 SFT seeds) |
| 1e-4 | +0.0004 ± 0.0003 (n 3, 3/3 > 0, one-sided p 0.066, Holm p 0.132; 95% CI [-0.0003, +0.0012]; 2-sd rule not met) | +0.0013 ± 0.0003 (n 3, 3/3 > 0, one-sided p 0.008; 95% CI [+0.0006, +0.0021]; 2-sd rule met) | no difference shown (n = 3 SFT seeds) |

**SFT-seed spread on Track N (A32.5, 1e-4):** matched-norm B − C with SFT seed 0 → seed 1: pretraining seed 0: +0.0050 → +0.0048; pretraining seed 1: +0.0059 → +0.0055; pretraining seed 2: +0.0046 → +0.0028 (mean |difference| 0.0008; the pretraining-seed sd at 1e-4 is in the SFT table above).

### RL: B − C forgetting (W1's measurement of the step-300 finals)

| comparison | B − C Δ val_fwe |
| --- | --- |
| matched RL LR 3e-05 | +0.0022 ± 0.0010 (n 6, 6/6 > 0, one-sided p 0.001; 95% CI [+0.0012, +0.0033]; 2-sd rule met) |
| matched RL LR 1e-05 | +0.0001 ± 0.0004 (n 6, 5/6 > 0, one-sided p 0.201; 95% CI [-0.0002, +0.0005]; 2-sd rule not met) |
| matched RL LR 1e-04 | +0.0099 ± 0.0111 (n 6, 5/6 > 0, one-sided p 0.040; 95% CI [-0.0017, +0.0216]; 2-sd rule not met); no RL gain: seed 1 C |
| matched update norm at RL LR 3e-5 (C interpolated between its 1e-5 and 3e-5 finals) | +0.0029 ± 0.0007 (n 6, 6/6 > 0, one-sided p < 0.001; 95% CI [+0.0021, +0.0036]; 2-sd rule met) |

### RL at a directly matched move (A32.2): B @ 3e-5 vs C @ 2.6e-5

B − C Δ val_fwe: +0.0030 ± 0.0005 (n 6, 6/6 > 0, one-sided p < 0.001; 95% CI [+0.0024, +0.0036]; 2-sd rule met). Reading: B forgets more than C at a matched RL move (n = 6).

| seed | ‖Δθ‖ B / C | Δ val_fwe B | Δ val_fwe C | B − C | C gained no RL accuracy |
| --- | --- | --- | --- | --- | --- |
| 0 | 3.68 / 3.79 | +0.0061 | +0.0031 | +0.0030 |  |
| 1 | 3.88 / 3.87 | +0.0067 | +0.0037 | +0.0030 |  |
| 2 | 4.04 / 4.10 | +0.0067 | +0.0041 | +0.0026 |  |
| 3 | 3.90 / 3.85 | +0.0062 | +0.0029 | +0.0034 |  |
| 4 | 3.93 / 3.83 | +0.0069 | +0.0031 | +0.0038 |  |
| 5 | 3.72 / 3.96 | +0.0044 | +0.0022 | +0.0022 |  |

### RL at a matched small move (A33.1): B @ 1e-5 vs C @ 7e-6

B − C Δ val_fwe (primary): +0.0005 ± 0.0003 (n 6, 6/6 > 0, one-sided p 0.002; 95% CI [+0.0003, +0.0008]; 2-sd rule met). Reading: B forgets more than C at a matched small RL move (n = 6).
Beside it, C linear in norm between its 7e-6 and 1e-5 finals, read at B's norm: +0.0005 ± 0.0003 (n 6, 6/6 > 0, one-sided p 0.002; 95% CI [+0.0003, +0.0008]; 2-sd rule not met).

| seed | ‖Δθ‖ B / C | Δ val_fwe B | Δ val_fwe C | B − C | B − C (C at B's norm) | C gained no RL accuracy |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 1.53 / 1.57 | +0.0010 | +0.0005 | +0.0005 | +0.0005 (extrapolated) |  |
| 1 | 1.55 / 1.56 | +0.0009 | +0.0007 | +0.0001 | +0.0001 (extrapolated) |  |
| 2 | 1.64 / 1.63 | +0.0009 | +0.0003 | +0.0006 | +0.0006 |  |
| 3 | 1.60 / 1.61 | +0.0009 | +0.0004 | +0.0006 | +0.0006 (extrapolated) |  |
| 4 | 1.56 / 1.58 | +0.0009 | +0.0004 | +0.0004 | +0.0004 (extrapolated) |  |
| 5 | 1.55 / 1.68 | +0.0006 | -0.0002 | +0.0009 | +0.0010 (extrapolated) |  |

### RL at a large move (A33.2): B @ 1e-4 vs C at B's norm (C between its 3e-5 and 1e-4 finals)

B − C Δ val_fwe at B's norm: +0.0123 ± 0.0113 (n 6, 5/6 > 0, one-sided p 0.023; 95% CI [+0.0004, +0.0242]; 2-sd rule not met); without seeds where an arm gained no RL accuracy: +0.0158 ± 0.0084 (n 5, 5/5 > 0, one-sided p 0.007; 95% CI [+0.0054, +0.0261]; 2-sd rule not met).

| seed | ‖Δθ‖ B | C's norms (3e-5, 1e-4) | Δ val_fwe B | Δ val_fwe C at B's norm | B − C | no RL gain |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 10.32 | 4.16, 10.90 | +0.0366 | +0.0311 | +0.0055 |  |
| 1 | 11.04 | 4.38, 11.33 | +0.0491 | +0.0542 | -0.0051 | C |
| 2 | 11.39 | 4.56, 11.89 | +0.0638 | +0.0377 | +0.0262 |  |
| 3 | 11.49 | 4.22, 11.00 | +0.0542 | +0.0385 (extrapolated) | +0.0158 |  |
| 4 | 11.09 | 4.22, 12.89 | +0.0578 | +0.0363 | +0.0214 |  |
| 5 | 10.84 | 4.32, 11.00 | +0.0444 | +0.0345 | +0.0099 |  |

### W5 at matched RL LR (A31): k = 1 → k = 4 rise in Δ val_fwe, A and B both at RL LR 3e-5

| seed | A k1 → k4 | B k1 → k4 | B's rise − A's rise | pass@1 A k1 → k4 | pass@1 B k1 → k4 |
| --- | --- | --- | --- | --- | --- |
| 0 | +0.0045 → +0.1477 | +0.0061 → +0.1626 | +0.0133 | 0.786 → 0.807 | 0.834 → 0.807 |
| 1 | +0.0041 → +0.1602 | +0.0067 → +0.1599 | -0.0029 | 0.800 → 0.823 | 0.866 → 0.841 |
| 2 | +0.0055 → +0.1357 | +0.0067 → +0.2132 | +0.0762 | 0.742 → 0.749 | 0.825 → 0.823 |

Reading (A31): the thesis' prediction does not hold at matched LR.

## Same-direction forgetting probe (A30, exploratory)

Generated by `analysis/phase15/probe.py` from `tools/p15_probe.py`'s outputs; do not edit. Δ val_fwe (nats) of each model moved along an RL update (RL LR 3e-5, step 300), paired tokens.

| seed | ‖dB‖ | ‖dC‖ | t | B along dC | C along dB | R | B along dB (own) | C along dC (own) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 4.33 | 4.71 | 0.5 | +0.0012 | +0.0010 | 1.25 | — | — |
| 0 | 4.33 | 4.71 | 1 | +0.0050 | +0.0039 | 1.28 | +0.0061 | +0.0034 |
| 0 | 4.33 | 4.71 | 2 | +0.0210 | +0.0161 | 1.30 | +0.0261 | +0.0152 |
| 0 | | | random | +0.0001 | +0.0001 | 1.03 | | |
| 1 | 4.64 | 5.11 | 0.5 | +0.0015 | +0.0016 | 0.94 | — | — |
| 1 | 4.64 | 5.11 | 1 | +0.0064 | +0.0054 | 1.19 | +0.0067 | +0.0047 |
| 1 | 4.64 | 5.11 | 2 | +0.0272 | +0.0197 | 1.38 | +0.0277 | +0.0208 |
| 1 | | | random | +0.0001 | +0.0002 | 0.73 | | |
| 2 | 4.87 | 5.34 | 0.5 | +0.0017 | +0.0007 | 2.34 | — | — |
| 2 | 4.87 | 5.34 | 1 | +0.0070 | +0.0036 | 1.93 | +0.0067 | +0.0060 |
| 2 | 4.87 | 5.34 | 2 | +0.0296 | +0.0163 | 1.82 | +0.0283 | +0.0245 |
| 2 | | | random | +0.0001 | -0.0000 | -3.72 | | |
| 3 | 4.66 | 4.80 | 0.5 | +0.0013 | +0.0003 | 4.20 | — | — |
| 3 | 4.66 | 4.80 | 1 | +0.0054 | +0.0025 | 2.14 | +0.0062 | +0.0034 |
| 3 | 4.66 | 4.80 | 2 | +0.0230 | +0.0130 | 1.77 | +0.0258 | +0.0163 |
| 3 | | | random | +0.0002 | +0.0002 | 0.71 | | |
| 4 | 4.70 | 4.81 | 0.5 | +0.0012 | +0.0006 | 2.04 | — | — |
| 4 | 4.70 | 4.81 | 1 | +0.0055 | +0.0034 | 1.61 | +0.0069 | +0.0034 |
| 4 | 4.70 | 4.81 | 2 | +0.0241 | +0.0160 | 1.51 | +0.0293 | +0.0166 |
| 4 | | | random | +0.0001 | +0.0001 | 1.18 | | |
| 5 | 4.38 | 4.91 | 0.5 | +0.0012 | +0.0002 | 6.72 | — | — |
| 5 | 4.38 | 4.91 | 1 | +0.0050 | +0.0018 | 2.80 | +0.0044 | +0.0028 |
| 5 | 4.38 | 4.91 | 2 | +0.0213 | +0.0095 | 2.24 | +0.0186 | +0.0146 |
| 5 | | | random | +0.0001 | +0.0001 | 2.60 | | |

**Reading:** mixed (A30's reading, 6 seeds): R = ΔL(B + t·dC) / ΔL(C + t·dB) at t = 1: 1.28, 1.19, 1.93, 2.14, 1.61, 2.80; t = 2: 1.30, 1.38, 1.82, 1.77, 1.51, 2.24; random direction: 1.03, 0.73, -3.72, 0.71, 1.18, 2.60.

## Open decisions for the human (STATUS)

(made provisionally overnight; reversible)

1. **W7 task set (A20).** R4's harder Track S set failed its B_S pass@1 ≤ 0.70 check on every R4 choice, so per the X1
   precedent it was stopped; W7 runs on the **main Track S config**. RL seeds 1–2: **restored by your answer (A24)**.
   Still open: the main-config choice itself (the alternative is no W7 RL, "not run (R4)", as W4).
2. **Checkpoints not on the Hub (W8): DECIDED — you said yes (16:10) to a short-lived read-only SAS.** 33 RL runs that
   ran on Azure ML lanes had their checkpoints only in the workspace blob store (116 folders, 48.3 GB without
   `trainer_state.pt`). A container SAS (read only, HTTPS only, expires 22:10 IST) was written straight into a file on
   crl-t4-01 (same region as the blob store; never printed or committed); `tools/p15_blob_to_hub_vm.py` copies each run
   to `runs/<run>/checkpoints/` on the Hub (sizes checked, one commit per run) from the manifest of
   `tools/p15_blob_manifest.py`. First pass started 16:13 (≈ 80 MB/s); A33.1's six lanes follow when they finish
   (`runs/watch/blob2hub_a33.sh`), then the SAS file is deleted on the VM. `HUB.md` is regenerated in the final rebuild.

## Amendments (configs/phase15/PREREG.md)

| # | dated | first sentence |
| --- | --- | --- |
| A1 | 2026-12-29 00:35 IST, before any W3c step; decided by the hu | The prompt's R1 extends each run from its step-300 checkpoint with its optimizer state. |
| A2 | 2026-12-29 00:35 IST | The human (2026-12-29, ≈ 00:25): "do runs in parallel using full azure capacity". |
| A3 | 2026-12-29 00:47 IST, committed 00:48 `05a4654`; an independ | These replace or complete the text above; where they conflict, A3 wins. |
| A4 | 2026-12-29 00:50 IST, committed `48132dd`; the human's decis | 1. |
| A5 | 2026-12-29 01:20 IST, before any W2, W4-RL, W6 or W7 step; d | 1. |
| A6 | 2026-12-29 01:30 IST; the human: "there is no issue of cost, | 1. |
| A7 | 2026-12-29 01:42 IST; human: "too much time ... use free ava | The 300-step side runs move to one Kaggle account (`vivekgupta008`, 2 kernels × 2 T4, `configs/phase15/kaggle_plan.json`) so the 4 Azure T4s go straight to W3c: W3a's C and D at 1e-4 (their 3e-5 compa |
| A8 | 2026-12-29 01:43 IST; human: "also can use runpod with the b | W6 seed 3's pretraining (stable 0.8B → B, C, E05, E10, E25, E50, D = merge of C's snapshots; `train.runpod_chain --plan seed --seed 3 --peak_lr 0.002`) runs on one RunPod RTX 4090, the GPU type of see |
| A9 | 2026-12-29 01:46 IST; human: "be sure you are not running co | The scope is cut to what the gates G2–G6 and the reviewer's points need; A4.4(b) and A6.3 are revoked. 1. |
| A10 | 2026-12-29 01:56 IST; human: run the queued Kaggle T4 runs o | RunPod had no T4-class GPU in stock (every A4000–4090/L4/L40 unavailable; only A100/H100 at ≥ $2.09/h, ≈ 2 h for the $4.45 left), so the 9 side runs go one by one to the Azure A100, the GPU type RunPo |
| A11 | 2026-12-29 01:58 IST; human: "use colab t4" | Two Colab T4 lanes (the human's own account and Abhinav Raj's, the collaborator approved for this project in Phase 1; one lane each) take 6 of the side runs, on the GPU type of their Phase 1 originals |
| A12 | 2026-12-29 02:05 IST | W5's six k = 4 runs (`configs/phase15/jobs/40_w5.json`) first go to a Colab T4 lane run by the human (`p15d`); a run's forgetting is measured on the lane right after it ends, with W1's settings (paire |
| A13 | 2026-12-29 02:06 IST; dependency audit, no new data seen | 1. |
| A14 | 2026-12-29 02:41 IST; free Azure ML low-priority quota, 24 v | Six lanes on an Azure ML low-priority cluster of Standard_NC4as_T4_v3 nodes (the GPU of the Azure T4 VMs; driver 550 with CUDA 13 forward compatibility from the official nvidia/cuda:13.0.0 image, prob |
| A15 | 2026-12-29 04:49 IST; the human: "use all available GPUs pro | W2's 36 SFT runs run on one Kaggle account (2 kernels × 2 T4, `configs/phase15/kaggle_plan_w2.json`; `tools/p15_two_lanes.py` → `tools/colab_rl.py` → the same `sft.sft` call and data as `tools/p15_sft |
| A16 | 2026-12-29 06:11 IST; scheduling only, no analysis change | (1) W7: the converted SmolLM2 checkpoint at step 0 carries Phase 1's accum (16); it is re-stamped to the job's 64 (SmolLM2's real batch, A5) exactly as Phase 1 re-stamps its data_id: only at step 0, w |
| A17 | 2026-12-29 06:17 IST; data seen: W4's R4 calibration of seed | R4 discards all five kinds (A's pass@64 ≤ 0.06 at every size; pass@1 ≤ 0.008 everywhere; 50–70% of A's and B's samples reach 256 tokens without the marker). |
| A18 | 2026-12-29 08:51 IST; data seen: W2's 36 runs and G3; W1's R | G3 fails (logged 08:47); the Decision's NO-GO for scaling stands and nothing below can change it. |
| A19 | 2026-12-29 11:58 IST; engineering fault, no analysis change | W6 seed 4's stable run was stopped by stability clause 2 at step 62 ("loss 6.52 > 1.5 × running min 4.01"). |
| A20 | 2026-12-29 12:19 IST; data seen: W7's R4 calibration of A_S, | R4 picks add 1, sub 1, sort 2, all with B_S pass@1 > 0.70: A3.16's check fails; as in X1, the harder set is stopped, not substituted. |
| A21 | 2026-12-29 15:04 IST; data seen: none, an operations inciden | After the A100's spot reboot (about 14:05), W6 seed 4's chain resumed n-s4-stable from its step-4276 checkpoint. |
| A22 | 2026-12-29 15:10 IST; data seen: none from W7 SFT; W7 RL A_S | W7's SFT forgetting sets. |
| A23 | 2026-12-29 18:22 IST; scheduling and W7 step 2 only; no rule | (1) W6 seed 4's RL notebook waited in Kaggle's queue while three Azure T4 VMs were idle, so it was withdrawn before it started. |
| A24 | 2026-12-29 18:51 IST; the human, answering A20's open questi | W7's RL-seed replicates are restored as the prompt designed them: RL seeds 1 and 2 for A_S (3e-5) and B_S (1e-5), on the main Track S config (A20), 1,500 steps with keep_every 300, R1 read post hoc as |
| A25 | 2026-12-29 20:23 IST; scheduling only, no rule or analysis c | (1) W1's three A100 parts were unbalanced: part 1 had 16 items left with 4 trace items (about 70 min each), about 7 h, against about 4 h for parts 0 and 2. |
| A26 | 2026-12-29 23:06 IST; scheduling only; the human: "use all a | (1) W6 seed 5's pre-RL measurements move from Azure ML lane aml35 (still queued, about 5 T4-hours as one lane) to the two Azure T4 VMs that W6 seed 4's B and C free at about 23:20. |
| A27 | 2026-12-30 03:15 IST; the human: "use all available gpus pro | A6.3 dropped W6's E arms for time and reported the dose mediation on Phase 1's 18 points; that entry stays in `decisions.jsonl` as logged. |
| A28 | 2026-12-30 04:07 IST; the human: "do other gpu runs that are | Two exploratory robustness checks of the claims the verdict leans on. |
| A29 | 2026-12-30 04:14 IST; an independent methods review by a sec | The review's points, adopted before seeds 3–5's data: (a) G3's matched-accuracy read favours B by construction (a* is C's own step-300 value, B crosses it about half-way); (b) at the same LR B moves l |
| A30 | 2026-12-30 04:39 IST; the methods review's item 3; data seen | Exploratory mechanism probe, loss-only (`tools/p15_probe.py`, A100): seeds 0–2, the RL 3e-5 updates dB and dC (step-300 finals minus their inits). |
| A31 | 2026-12-30 04:56 IST; the methods review: W5 compares A at R | Exploratory: RL B at 3e-5 with k = 4 updates per batch, seeds 0–2, 300 steps, W5's recipe (`updates_per_batch=4`, W1's loss measurement on the lane), Kaggle and Colab T4s. |
| A32 | 2026-12-30 12:16 IST; the human: "use all available gpus"; d | Exploratory checks of the new reading ("the cooled-down model forgets more per unit of parameter movement"); no gate, nothing re-decided. |
| A33 | 2026-12-30 15:41 IST; the human: "use all available gpus - a | Exploratory: does the RL result of A32.2 ("B forgets more than C at a matched RL move", one move size) hold at a smaller and a larger RL move? No gate, nothing re-decided. |
