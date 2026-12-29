# Phase 2 compute estimate (from Phase 1.5's measured rates)

Source: `results/phase15/phase2_estimate.json` (`python3 tools/phase2_estimate.py`).

**Measured.** 81M pretraining alone on the A100: 150,813 tokens/s, i.e. 23.5% of bf16 peak (6N FLOPs/token). RL seconds per step: 81M 11.65 (A100), 14.83 (T4); 135M 21.24 (T4), so step time ∝ N^0.71 on the T4. SFT 300 steps = 0.32 × RL 300 steps; an off-policy k = 4 batch = 1.79 × an RL step. A100 Spot $0.970/h (NC24ads A100 v4, Southeast Asia, retail API 2026-12-30).

**Assumed.** Pretraining at the 81M model's MFU (an upper bound on hours: MFU usually rises with size) or at 40%; RL step time ∝ N^α from the A100's 81M rate, α measured or 1.0; +20% for Spot evictions; forgetting evals 0.15 h (360M) / 0.5 h (1.7B) per final.

| plan | pretraining | RL step scaling | 360M A100-h | 1.7B A100-h | total A100-h | Spot cost |
| --- | --- | --- | --- | --- | --- | --- |
| 2a gate pilot (360M: G3 again) | measured MFU | alpha measured | 93 | 0 | 93 | $91 |
| 2a gate pilot (360M: G3 again) | measured MFU | alpha 1.0 | 110 | 0 | 110 | $106 |
| 2a gate pilot (360M: G3 again) | 40% MFU | alpha measured | 69 | 0 | 69 | $67 |
| 2a gate pilot (360M: G3 again) | 40% MFU | alpha 1.0 | 85 | 0 | 85 | $83 |
| full | measured MFU | alpha measured | 706 | 1,528 | 2,234 | $2,167 |
| full | measured MFU | alpha 1.0 | 1,053 | 3,543 | 4,597 | $4,460 |
| full | 40% MFU | alpha measured | 681 | 1,489 | 2,171 | $2,106 |
| full | 40% MFU | alpha 1.0 | 1,029 | 3,505 | 4,534 | $4,399 |
| half | measured MFU | alpha measured | 440 | 643 | 1,083 | $1,051 |
| half | measured MFU | alpha 1.0 | 656 | 1,416 | 2,071 | $2,010 |
| half | 40% MFU | alpha measured | 424 | 604 | 1,028 | $997 |
| half | 40% MFU | alpha 1.0 | 639 | 1,377 | 2,016 | $1,956 |

Per-unit rates in the central case (measured MFU, measured α): pretraining 8.2 A100-h (360M) / 38.9 A100-h (1.7B) per 1B-token branch; RL 34 s (360M) / 101 s (1.7B) per step, so 300 steps = 2.8 / 8.4 A100-h.
