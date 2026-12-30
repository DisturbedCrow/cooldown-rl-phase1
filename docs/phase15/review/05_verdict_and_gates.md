# 5. Verdict and the gates (G2–G6)

## Verdict

*From [docs/PHASE15.md](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/docs/PHASE15.md), section “Verdict”.*


**NO-GO** — G3 failed (Decision: NO-GO if G3 fails or G6 fails).

| gate | decided (IST) | outcome |
| --- | --- | --- |
| G2 | 2026-12-30 00:51 | FAIL |
| G3 | 2026-12-29 08:47 | G3 FAIL: B's extra forgetting at matched accuracy is not > 2 paired-seed sd |
| G4 | 2026-12-29 12:20 | G4 PASS: final pass@1 explained by pre-RL pass@64 for every arm (head-start reading stands) |
| G5 | 2026-12-29 06:15 | not evaluable at 81M: R4 kept no OOD kind, so no OOD RL (A17) |
| G6 | 2026-12-29 05:10 | G6 pass: Phase 1 CIs stand; decomposition reported |

**Reasons, in the data's words:**

- **G3 (FAIL).** The pre-registered statistic does not show extra forgetting for the cooled-down model B: at matched in-distribution accuracy B − C Δ `val_fwe` -0.00093 nats (paired-seed sd 0.00015, n = 3; the gate needs B − C > 2 sd). At matched steps +0.00003 ± 0.00035. B − C gain -0.350 (95% CI -0.453 to -0.246). By the Decision this is NO-GO for scaling the original question. **Caveat (A29, a methods review):** matched accuracy favours B by construction (`a*` is C's own step-300 value; B starts near it and is read after few steps), and at the same LR B moves less; the matched-update-norm read below does not agree with 'no excess forgetting'.
- **G2 (FAIL).** Every arm's mean Δ `val_fwe` after RL at its pick is far below 0.02 nats (A 0.0047 (sd 0.0007), B 0.0009 (sd 0.0001), C 0.0047 (sd 0.0013), D 0.0030 (sd 0.0006)), but the arms differ by more than 2 × seed sd for A-B, A-D, B-C, B-D. B forgets least **at the picks only**, because its pick is the lowest RL LR (1e-5 against 3e-5). At matched RL LR: at 3e-5 A 0.0047, B 0.0065, C 0.0047, D 0.0030; at 1e-5 A 0.0010, B 0.0009, C 0.0009, D 0.0005 — about 5.9× from 1e-5 to 3e-5, and up to 2.1× between arms at 3e-5, where B forgets most (exploratory: G2 is read at the picks). RL forgets little at this scale in absolute terms.
- **G4 (PASS).** RL runs to the 1,500-step cap (R1 said 'continue' at every boundary before it). Every arm's final pass@1 is within ±1.5 seed sd of the fit on pre-RL pass@64, but the fit slope is only 0.048: pre-RL pass@64 explains little; the finding is that the arms converge. B − A +0.017, C − A +0.023, B − C -0.006 at the cap: the head start mostly closes.
- **G6 (PASS).** Hardware replicates differ by +0.001, -0.003 (limit 0.03); RL-seed sd A 0.0032, B 0.0028 (limit 0.02).
- **R5 (C-B) (equivalent).** On 6 pretraining seeds at step 1500: mean +0.0083, 90% CI [-0.0014, +0.0181] against the ±0.02 margin (paired TOST, computed once). The upper bound is close to the margin, and the margin is about the size of B − A at the cap (G4).
- **R5 (D-B) (equivalent).** On 6 pretraining seeds at step 300: mean -0.0044, 90% CI [-0.0134, +0.0047] against the ±0.02 margin (paired TOST, computed once). Read at step 300, not at saturation (A9.1).
- **G5 (not evaluable).** R4 found no OOD task size with A's pass@64 ≥ 0.10, so no OOD RL ran (A17). The exploratory OOD SFT's B − C at matched accuracy (A18.3) has an sd as large as the in-distribution effect, so it is no evidence either way (A29).
- **W5 (caveat, A29).** The off-policy comparison runs A at RL LR 3e-5 and B at 1e-5, so part of A's larger rise in forgetting under k = 4 may be the LR.

**After the robustness checks (exploratory: A28–A30; G3 and the Decision are not re-read):**

- **SFT at 3e-5:** B − C Δ `val_fwe` at matched update norm +0.0011 ± 0.0005 nats, 6/6 seeds > 0, one-sided p 0.002, Holm p 0.002; at 300 steps +0.0003 ± 0.0006 nats, 4/6 seeds > 0, one-sided p 0.098; at G3's matched accuracy -0.0006 ± 0.0005 nats, 1/6 seeds > 0, one-sided p 0.982. Reading (A29): B forgets more than C per unit move (n = 6). Reading (A28): no difference shown (n = 6).
- **SFT at 1e-4:** B − C Δ `val_fwe` at matched update norm +0.0054 ± 0.0007 nats, 6/6 seeds > 0, one-sided p < 0.001, Holm p < 0.001; at 300 steps +0.0031 ± 0.0010 nats, 6/6 seeds > 0, one-sided p < 0.001; at G3's matched accuracy +0.0016 ± 0.0023 nats, 5/6 seeds > 0, one-sided p 0.071. Reading (A29): B forgets more than C per unit move (n = 6). Reading (A28): B forgets more than C at matched steps (n = 6).
- **SFT at 2e-4:** B − C Δ `val_fwe` at matched update norm +0.0091 ± 0.0026 nats, 6/6 seeds > 0, one-sided p < 0.001; at 300 steps +0.0056 ± 0.0043 nats, 5/6 seeds > 0, one-sided p 0.012; at G3's matched accuracy -0.0008 ± 0.0050 nats, 2/6 seeds > 0, one-sided p 0.637. (3 seed(s) flagged 'LR too high'.)
- **SFT at 3e-4:** B − C Δ `val_fwe` at matched update norm +0.0176 ± 0.0050 nats, 6/6 seeds > 0, one-sided p < 0.001, Holm p < 0.001; at 300 steps +0.0196 ± 0.0105 nats, 6/6 seeds > 0, one-sided p 0.003; at G3's matched accuracy -0.0047 ± 0.0096 nats, 1/6 seeds > 0, one-sided p 0.857. Reading (A29): B forgets more than C per unit move (n = 6). Reading (A28): B forgets more than C at matched steps (n = 6). (3 seed(s) flagged 'LR too high'.)
- **SFT, every seed × LR pair:** B − C > 0 at matched update norm in 24/24 (one-sided sign test p 0.0000).
- **RL at matched RL LR 3e-05:** B − C Δ `val_fwe` +0.0022 ± 0.0010 nats, 6/6 seeds > 0, one-sided p 0.001.
- **RL at matched RL LR 1e-05:** B − C Δ `val_fwe` +0.0001 ± 0.0004 nats, 5/6 seeds > 0, one-sided p 0.201.
- **RL at matched RL LR 1e-04:** B − C Δ `val_fwe` +0.0099 ± 0.0111 nats, 5/6 seeds > 0, one-sided p 0.040.
- **RL at matched update norm (RL LR 3e-5):** B − C +0.0029 ± 0.0007 nats, 6/6 seeds > 0, one-sided p < 0.001.
- **RL at a directly matched move (A32.2: C at RL LR 2.6e-5 vs B at 3e-5):** B − C +0.0030 ± 0.0005 nats, 6/6 seeds > 0, one-sided p < 0.001. Reading: B forgets more than C at a matched RL move (n = 6).
- **RL at a matched small move (A33.1: C at RL LR 7e-6 vs B at 1e-5):** B − C +0.0005 ± 0.0003 nats, 6/6 seeds > 0, one-sided p 0.002; C at B's norm (between its 7e-6 and 1e-5 finals) +0.0005 ± 0.0003 nats, 6/6 seeds > 0, one-sided p 0.002. Reading: B forgets more than C at a matched small RL move (n = 6).
- **RL at a large move (A33.2: B at RL LR 1e-4, C at B's norm between its 3e-5 and 1e-4 finals):** B − C +0.0123 ± 0.0113 nats, 5/6 seeds > 0, one-sided p 0.023; without seeds where an arm gained no RL accuracy +0.0158 ± 0.0084 nats, 5/5 seeds > 0, one-sided p 0.007.
- **Track S (SmolLM2-135M; A32.1), SFT at 1e-5:** `B_S` − `C_S` at matched update norm -0.0000 ± 0.0001 nats, 2/3 seeds > 0, one-sided p 0.555, Holm p 0.555 (paired by SFT seed, one pretraining seed). Reading: no difference shown (n = 3 SFT seeds).
- **Track S (SmolLM2-135M; A32.1), SFT at 3e-5:** `B_S` − `C_S` at matched update norm +0.0004 ± 0.0000 nats, 3/3 seeds > 0, one-sided p 0.002, Holm p 0.005 (paired by SFT seed, one pretraining seed). Reading: `B_S` forgets more than `C_S` per unit move (n = 3 SFT seeds).
- **Track S (SmolLM2-135M; A32.1), SFT at 1e-4:** `B_S` − `C_S` at matched update norm +0.0004 ± 0.0003 nats, 3/3 seeds > 0, one-sided p 0.066, Holm p 0.132 (paired by SFT seed, one pretraining seed). Reading: no difference shown (n = 3 SFT seeds).
- **W5 at matched RL LR 3e-5 (A31):** k = 1 → k = 4 rise in Δ `val_fwe`, A +0.143, +0.156, +0.130; B +0.157, +0.153, +0.206 nats (seeds 0, 1, 2). Reading: the thesis' prediction does not hold at matched LR.
- **Same-direction probe (A30):** mixed (A30's reading, 6 seeds): R = ΔL(B + t·dC) / ΔL(C + t·dB) at t = 1: 1.28, 1.19, 1.93, 2.14, 1.61, 2.80; t = 2: 1.30, 1.38, 1.82, 1.77, 1.51, 2.24; random direction: 1.03, 0.73, -3.72, 0.71, 1.18, 2.60.
- **A28.1's fixed statement applies:** The published direction (cooldown → more forgetting) appears at larger SFT moves at 81M; G3's NO-GO rests on the R8-picked LR and on G3's matched-accuracy read (A28.1's fixed text).
- **Net:** the NO-GO stands by the pre-registered Decision, but its stated reason ('no excess forgetting') is not what the matched-update-norm read shows: per unit of parameter movement the cooled-down model forgets more under SFT (Holm p < 0.05 at 3e-5, 1e-4, 3e-4). In absolute terms the effect is small next to B's lower `val_fwe`: B starts 0.165 nats below C on average and is still 0.133 nats or more below C after every SFT run.

*For a reviewer: [`docs/phase15/FOR_REVIEWERS.md`](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/docs/phase15/FOR_REVIEWERS.md) says where every number comes from, what each claim rests on and its known weaknesses.*

## W1 — forgetting, coverage and KL after RL (gate G2)

*From [docs/PHASE15.md](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/docs/PHASE15.md), section “W1 — forgetting, coverage and KL after RL (gate G2)”.*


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

![Report figure `w1_forgetting_by_lr`](https://raw.githubusercontent.com/DisturbedCrow/cooldown-rl-phase1/master/analysis/phase15/fig/review/report_w1_forgetting_by_lr.png)

*PNG of `analysis/phase15/fig/w1_forgetting_by_lr.svg` (analysis/phase15/figures.py).* Data: `analysis/phase15/fig/w1_forgetting_by_lr.svg`. Script: [`analysis/phase15/review_figs.py`](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/phase15/review_figs.py).

![W1: RL forgetting by arm and RL LR (seeds 0–2)](https://raw.githubusercontent.com/DisturbedCrow/cooldown-rl-phase1/master/analysis/phase15/fig/review/09_w1_rl_forgetting_by_lr.png)

*Forgetting rises steeply with the RL LR for every arm. G2 compared each arm at its own LR pick (B's pick is the lowest), which is why the matched comparisons were added.* Data: `results/phase15/w1/w1_table.json`. Script: [`analysis/phase15/review_figs.py`](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/phase15/review_figs.py).

## W2 — the SFT contrast (gate G3)

*From [docs/PHASE15.md](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/docs/PHASE15.md), section “W2 — the SFT contrast (gate G3)”.*


Seed mean ± sd over seeds 0–2; Δ = value at step 300 − step 0; forgetting = Δ `val_fwe` (nats).

| arm | LR | pass1@300 | gain | Δ `val_fwe` | Δ `val_mix` | KL@300 | ‖Δθ‖@300 |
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

- `a*` per seed: 0.827, 0.843, 0.828
- forgetting B − C at matched accuracy: per seed -0.00079, -0.00110, -0.00090; mean -0.00093, sd 0.00015 (needs mean > 2 sd: False)
- secondary, matched steps (300): mean 0.00003, sd 0.00035
- gain B − C: per seed -0.308, -0.391, -0.351; mean -0.350, 95% CI [-0.453, -0.246] (≤ 0 or within noise: True)

**G3 FAIL: B's extra forgetting at matched accuracy is not > 2 paired-seed sd**

![W2: SFT learning curves, seeds 0–2](https://raw.githubusercontent.com/DisturbedCrow/cooldown-rl-phase1/master/analysis/phase15/fig/review/05_sft_learning_curves.png)

*pass@1 on 512 held-out problems (8 samples) during SFT. B and D start highest; A starts lowest (it has seen 0.2B fewer tokens).* Data: `results/phase15/w2/*/run/eval.jsonl`. Script: [`analysis/phase15/review_figs.py`](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/phase15/review_figs.py).

![Report figure `sft_vs_rl`](https://raw.githubusercontent.com/DisturbedCrow/cooldown-rl-phase1/master/analysis/phase15/fig/review/report_sft_vs_rl.png)

*PNG of `analysis/phase15/fig/sft_vs_rl.svg` (analysis/phase15/figures.py).* Data: `analysis/phase15/fig/sft_vs_rl.svg`. Script: [`analysis/phase15/review_figs.py`](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/phase15/review_figs.py).

## W3c — RL to saturation (gate G4)

*From [docs/PHASE15.md](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/docs/PHASE15.md), section “W3c — RL to saturation (gate G4)”.*


Saturation step `S*` = 1500 (R1 stop).

| arm | pre-RL pass@64 | pass@1 at `S*` (mean ± sd) | residual | band (1.5 sd) | within |
|---|---|---|---|---|---|
| A | 0.824 | 0.898 ± 0.016 | -0.0096 | 0.0236 | True |
| B | 0.993 | 0.915 ± 0.013 | -0.0053 | 0.0192 | True |
| C | 0.889 | 0.921 ± 0.018 | +0.0113 | 0.0269 | True |

Fit: logit(y) = 2.211 + 0.048 · logit(p̃). B − A +0.017, C − A +0.023, B − C -0.006 at `S*`.

R2: 45 run-boundary checks, 0 collapsed.

**G4 PASS: final pass@1 explained by pre-RL pass@64 for every arm (head-start reading stands)**

![Report figure `w3c_saturation`](https://raw.githubusercontent.com/DisturbedCrow/cooldown-rl-phase1/master/analysis/phase15/fig/review/report_w3c_saturation.png)

*PNG of `analysis/phase15/fig/w3c_saturation.svg` (analysis/phase15/figures.py).* Data: `analysis/phase15/fig/w3c_saturation.svg`. Script: [`analysis/phase15/review_figs.py`](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/phase15/review_figs.py).

## W4 — method × task set, B − C (gate G5)

*From [docs/PHASE15.md](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/docs/PHASE15.md), section “W4 — method × task set, B − C (gate G5)”.*


B − C differences paired by pretraining seed (mean ± sd over seeds 0–2). Forgetting = Δ `val_fwe` (nats); gain = in-distribution pass@1 change over the run. Source: `results/phase15/w4/w4_table.json` (`python -m analysis.phase15.w4`).

| method | task set | B − C forgetting | B − C forgetting at matched accuracy | B − C gain or final pass@1 | source |
| --- | --- | --- | --- | --- | --- |
| RL | in-distribution | -0.0038 ± 0.0013 | — | final pass@1 +0.021 ± 0.019 | W1 at the RL picks (B 1e-5, C 3e-5), paired by seed |
| SFT | in-distribution | +0.0000 ± 0.0004 (step 300) | -0.0009 ± 0.0002 | gain -0.350 ± 0.042 | G3 (W2 at the R8 picks) |
| SFT | OOD (gcd 2 + base 4) | -0.0001 ± 0.0025 (step 300) | -0.0002 ± 0.0025 | gain +0.027 ± 0.022 | A18.3 (W4 SFT, exploratory) |
| RL | OOD | not run | — | — | not run: R4 kept no OOD kind (A's pass@64 < 0.10 at every size; A17), so G5 is not evaluable at 81M |

*Included unchanged from [analysis/phase15/W2.md](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/phase15/W2.md) (generated; do not edit here).*


Seed mean ± sd over seeds 0–2; Δ = value at step 300 − step 0; forgetting = Δ `val_fwe` (nats).

| arm | LR | pass1@300 | gain | Δ `val_fwe` | Δ `val_mix` | KL@300 | ‖Δθ‖@300 |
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

## R8 picks

- A: 1e-04 (interior); seed means 1e-05 0.718, 3e-05 0.786, 1e-04 0.802, 3e-04 0.681
- B: 3e-05 (interior); seed means 1e-05 0.844, 3e-05 0.861, 1e-04 0.814
- C: 3e-05 (interior); seed means 1e-05 0.779, 3e-05 0.833, 1e-04 0.830
- D: 3e-05 (interior); seed means 1e-05 0.820, 3e-05 0.848, 1e-04 0.823

## G3

- `a*` per seed: 0.827, 0.843, 0.828
- forgetting B − C at matched accuracy: per seed -0.00079, -0.00110, -0.00090; mean -0.00093, sd 0.00015 (needs mean > 2 sd: False)
- secondary, matched steps (300): mean 0.00003, sd 0.00035
- gain B − C: per seed -0.308, -0.391, -0.351; mean -0.350, 95% CI [-0.453, -0.246] (≤ 0 or within noise: True)

**G3 FAIL: B's extra forgetting at matched accuracy is not > 2 paired-seed sd**
