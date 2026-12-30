# 10. Second model family: Track S (SmolLM2-135M; W7, A32.1)

## W7 — Track S at SmolLM2's batch

*From [docs/PHASE15.md](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/docs/PHASE15.md), section “W7 — Track S at SmolLM2's batch”.*


Source: `results/phase15/w7/w7_table.json` (`python -m analysis.phase15.w7`). Exploratory after A20.

### Pre-RL (frozen main Track S config: add 3, sub 2, sort 7; 64 samples)

| arm | pass@1 | pass@8 | pass@64 |
| --- | --- | --- | --- |
| `A_S` | 0.068 | 0.353 | 0.785 |
| `B_S` | 0.853 | 0.975 | 0.992 |
| `C_S` | 0.849 | 0.962 | 0.982 |
| `D_S` | 0.768 | 0.945 | 0.975 |

### RL (`A_S` 3e-5, `B_S` 1e-5, `C_S` 3e-5, `D_S` 3e-5; cap 1,500)

R1 (post hoc): cap reached: not saturated at 1,500 steps — the contrasts are read at the cap (1500) and reported as not saturated. Noise threshold: ±0.0902 (Track S RL-seed sd {'A': 0.04510791237352389, 'B': 0.001252832382677462}).

| arm | runs | pass@1 at 300 | pass@1 at saturation |
| --- | --- | --- | --- |
| `A_S` | 3 | 0.736 | 0.801 |
| `B_S` | 3 | 0.973 | 0.984 |
| `C_S` | 1 | 0.976 | 0.993 |
| `D_S` | 1 | 0.960 | 0.985 |

| contrast | step | Track S | Track N | verdict |
| --- | --- | --- | --- | --- |
| A-B | 300 | -0.238 | -0.067 | same sign as Track N |
| C-B | 300 | +0.003 | -0.026 | within noise |
| D-B | 300 | -0.013 | -0.001 | within noise |
| A-B | 1500 | -0.184 | -0.017 | same sign as Track N |
| C-B | 1500 | +0.008 | +0.006 | within noise |
| D-B | 1500 | +0.001 | — | within noise |

### SFT (R8 on `B_S`; `A_S` at the pick; 300 steps)

| run | pass@1 0 → 300 | Δ `val_mix` | Δ `val_fwe` (FineWeb-Edu shard) | KL |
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

![W7: Track S RL curves (SmolLM2-135M at its real batch)](https://raw.githubusercontent.com/DisturbedCrow/cooldown-rl-phase1/master/analysis/phase15/fig/review/14_w7_track_s_rl.png)

*`A_S` − `B_S` has the same sign as Track N; `C_S` − `B_S` and `D_S` − `B_S` are within Track S's RL-seed noise.* Data: `results/phase15/w7/rl-p15-w7-s-*/eval.jsonl`. Script: [`analysis/phase15/review_figs.py`](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/phase15/review_figs.py).

## Second model family: Track S (SmolLM2-135M at its real batch; A32.1)

`B_S` − `C_S` at matched update norm, paired by SFT seed (one pretraining seed, so this is within-model variation).

| SFT LR | Δ `val_fwe` (FineWeb-Edu shard) | Δ `val_mix` | reading |
| --- | --- | --- | --- |
| 1e-5 | -0.0000 ± 0.0001 (n 3, 2/3 > 0, one-sided p 0.555, Holm p 0.555; 95% CI [-0.0002, +0.0002]; 2-sd rule not met) | +0.0001 ± 0.0000 (n 3, 3/3 > 0, one-sided p 0.066; 95% CI [-0.0000, +0.0002]; 2-sd rule not met) | no difference shown (n = 3 SFT seeds) |
| 3e-5 | +0.0004 ± 0.0000 (n 3, 3/3 > 0, one-sided p 0.002, Holm p 0.005; 95% CI [+0.0003, +0.0005]; 2-sd rule met) | +0.0006 ± 0.0001 (n 3, 3/3 > 0, one-sided p 0.007; 95% CI [+0.0003, +0.0009]; 2-sd rule met) | `B_S` forgets more than `C_S` per unit move (n = 3 SFT seeds) |
| 1e-4 | +0.0004 ± 0.0003 (n 3, 3/3 > 0, one-sided p 0.066, Holm p 0.132; 95% CI [-0.0003, +0.0012]; 2-sd rule not met) | +0.0013 ± 0.0003 (n 3, 3/3 > 0, one-sided p 0.008; 95% CI [+0.0006, +0.0021]; 2-sd rule met) | no difference shown (n = 3 SFT seeds) |

**SFT-seed spread on Track N (A32.5, 1e-4):** matched-norm B − C with SFT seed 0 → seed 1: pretraining seed 0: +0.0050 → +0.0048; pretraining seed 1: +0.0059 → +0.0055; pretraining seed 2: +0.0046 → +0.0028 (mean |difference| 0.0008; the pretraining-seed sd at 1e-4 is in the SFT table above).


![Second model family (Track S, SmolLM2-135M): `B_S` − `C_S` at matched update norm](https://raw.githubusercontent.com/DisturbedCrow/cooldown-rl-phase1/master/analysis/phase15/fig/review/13_track_s_sft.png)

*Same direction as Track N at 3e-5 and 1e-4, about a tenth of its size.* Data: `results/phase15/robust/robust.json`. Script: [`analysis/phase15/review_figs.py`](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/phase15/review_figs.py).

*Included unchanged from [analysis/phase15/W7.md](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/phase15/W7.md) (generated; do not edit here).*


Source: `results/phase15/w7/w7_table.json` (`python -m analysis.phase15.w7`). Exploratory after A20.

## Pre-RL (frozen main Track S config: add 3, sub 2, sort 7; 64 samples)

| arm | pass@1 | pass@8 | pass@64 |
| --- | --- | --- | --- |
| `A_S` | 0.068 | 0.353 | 0.785 |
| `B_S` | 0.853 | 0.975 | 0.992 |
| `C_S` | 0.849 | 0.962 | 0.982 |
| `D_S` | 0.768 | 0.945 | 0.975 |

## RL (`A_S` 3e-5, `B_S` 1e-5, `C_S` 3e-5, `D_S` 3e-5; cap 1,500)

R1 (post hoc): cap reached: not saturated at 1,500 steps — the contrasts are read at the cap (1500) and reported as not saturated. Noise threshold: ±0.0902 (Track S RL-seed sd {'A': 0.04510791237352389, 'B': 0.001252832382677462}).

| arm | runs | pass@1 at 300 | pass@1 at saturation |
| --- | --- | --- | --- |
| `A_S` | 3 | 0.736 | 0.801 |
| `B_S` | 3 | 0.973 | 0.984 |
| `C_S` | 1 | 0.976 | 0.993 |
| `D_S` | 1 | 0.960 | 0.985 |

| contrast | step | Track S | Track N | verdict |
| --- | --- | --- | --- | --- |
| A-B | 300 | -0.238 | -0.067 | same sign as Track N |
| C-B | 300 | +0.003 | -0.026 | within noise |
| D-B | 300 | -0.013 | -0.001 | within noise |
| A-B | 1500 | -0.184 | -0.017 | same sign as Track N |
| C-B | 1500 | +0.008 | +0.006 | within noise |
| D-B | 1500 | +0.001 | — | within noise |

## SFT (R8 on `B_S`; `A_S` at the pick; 300 steps)

| run | pass@1 0 → 300 | Δ `val_mix` | Δ `val_fwe` (FineWeb-Edu shard) | KL |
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
