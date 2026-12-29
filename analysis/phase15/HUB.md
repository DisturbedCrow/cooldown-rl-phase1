# Phase 1.5 checkpoint inventory

Source: `results/phase15/hub_inventory.json` (`python -m analysis.phase15.hub_check`), against the public repo `vivek008g/cooldown-rl-phase1-ckpts`.

| kind | where the model is | runs |
| --- | --- | --- |
| pretrain | Hub | 16 |
| pretrain | training | 12 |
| rl | Azure ML blob store: recoverable | 16 |
| rl | Colab: not kept | 5 |
| rl | Hub | 22 |
| sft | Azure ML lane: not kept | 9 |
| sft | Hub | 14 |
| sft | Kaggle lane, drop_checkpoints: not kept | 35 |

## Not on the Hub

| run | where |
| --- | --- |
| n-s3-E05 | training |
| n-s3-E10 | training |
| n-s3-E25 | training |
| n-s3-E50 | training |
| n-s4-E05 | training |
| n-s4-E10 | training |
| n-s4-E25 | training |
| n-s4-E50 | training |
| n-s5-E05 | training |
| n-s5-E10 | training |
| n-s5-E25 | training |
| n-s5-E50 | training |
| p15-w2-n-s0-A-lr1e-4 | Kaggle lane, drop_checkpoints (A15): not kept |
| p15-w2-n-s0-A-lr1e-5 | Kaggle lane, drop_checkpoints (A15): not kept |
| p15-w2-n-s0-A-lr3e-5 | Kaggle lane, drop_checkpoints (A15): not kept |
| p15-w2-n-s0-B-lr1e-4 | Kaggle lane, drop_checkpoints (A15): not kept |
| p15-w2-n-s0-B-lr1e-5 | Kaggle lane, drop_checkpoints (A15): not kept |
| p15-w2-n-s0-B-lr3e-5 | Kaggle lane, drop_checkpoints (A15): not kept |
| p15-w2-n-s0-C-lr1e-4 | Kaggle lane, drop_checkpoints (A15): not kept |
| p15-w2-n-s0-C-lr1e-5 | Kaggle lane, drop_checkpoints (A15): not kept |
| p15-w2-n-s0-C-lr3e-5 | Kaggle lane, drop_checkpoints (A15): not kept |
| p15-w2-n-s0-D-lr1e-4 | Kaggle lane, drop_checkpoints (A15): not kept |
| p15-w2-n-s0-D-lr1e-5 | Kaggle lane, drop_checkpoints (A15): not kept |
| p15-w2-n-s0-D-lr3e-5 | Kaggle lane, drop_checkpoints (A15): not kept |
| p15-w2-n-s1-A-lr1e-4 | Kaggle lane, drop_checkpoints (A15): not kept |
| p15-w2-n-s1-A-lr1e-5 | Kaggle lane, drop_checkpoints (A15): not kept |
| p15-w2-n-s1-A-lr3e-5 | Kaggle lane, drop_checkpoints (A15): not kept |
| p15-w2-n-s1-B-lr1e-4 | Kaggle lane, drop_checkpoints (A15): not kept |
| p15-w2-n-s1-B-lr1e-5 | Kaggle lane, drop_checkpoints (A15): not kept |
| p15-w2-n-s1-B-lr3e-5 | Kaggle lane, drop_checkpoints (A15): not kept |
| p15-w2-n-s1-C-lr1e-4 | Kaggle lane, drop_checkpoints (A15): not kept |
| p15-w2-n-s1-C-lr1e-5 | Kaggle lane, drop_checkpoints (A15): not kept |
| p15-w2-n-s1-C-lr3e-5 | Kaggle lane, drop_checkpoints (A15): not kept |
| p15-w2-n-s1-D-lr1e-4 | Kaggle lane, drop_checkpoints (A15): not kept |
| p15-w2-n-s1-D-lr1e-5 | Kaggle lane, drop_checkpoints (A15): not kept |
| p15-w2-n-s1-D-lr3e-5 | Kaggle lane, drop_checkpoints (A15): not kept |
| p15-w2-n-s2-A-lr1e-5 | Kaggle lane, drop_checkpoints (A15): not kept |
| p15-w2-n-s2-A-lr3e-5 | Kaggle lane, drop_checkpoints (A15): not kept |
| p15-w2-n-s2-B-lr1e-4 | Kaggle lane, drop_checkpoints (A15): not kept |
| p15-w2-n-s2-B-lr1e-5 | Kaggle lane, drop_checkpoints (A15): not kept |
| p15-w2-n-s2-B-lr3e-5 | Kaggle lane, drop_checkpoints (A15): not kept |
| p15-w2-n-s2-C-lr1e-4 | Kaggle lane, drop_checkpoints (A15): not kept |
| p15-w2-n-s2-C-lr1e-5 | Kaggle lane, drop_checkpoints (A15): not kept |
| p15-w2-n-s2-C-lr3e-5 | Kaggle lane, drop_checkpoints (A15): not kept |
| p15-w2-n-s2-D-lr1e-4 | Kaggle lane, drop_checkpoints (A15): not kept |
| p15-w2-n-s2-D-lr1e-5 | Kaggle lane, drop_checkpoints (A15): not kept |
| p15-w2-n-s2-D-lr3e-5 | Kaggle lane, drop_checkpoints (A15): not kept |
| p15-w2x-n-s0-B-lr3e-4 | Azure ML lane (aml11): no model file synced, not kept |
| p15-w2x-n-s0-C-lr3e-4 | Azure ML lane (aml11): no model file synced, not kept |
| p15-w2x-n-s1-B-lr3e-4 | Azure ML lane (aml11): no model file synced, not kept |
| p15-w2x-n-s1-C-lr3e-4 | Azure ML lane (aml12): no model file synced, not kept |
| p15-w2x-n-s2-B-lr3e-4 | Azure ML lane (aml12): no model file synced, not kept |
| p15-w2x-n-s2-C-lr3e-4 | Azure ML lane (aml12): no model file synced, not kept |
| rl-p15-w3a-n-s0-D-lr1e-4 | Colab (rl_lane_p15c): runtime ended, not kept |
| rl-p15-w3a-n-s1-C-lr1e-4 | Azure ML blob store (aml1): recoverable, steps [275, 300] |
| rl-p15-w3a-n-s2-C-lr1e-4 | Azure ML blob store (aml2): recoverable, steps [275, 300] |
| rl-p15-w3a-n-s2-D-lr1e-4 | Colab (guptarekha-colab): runtime ended, not kept |
| rl-p15-w3b-n-s0-A-lr3e-5-rlseed2 | Colab (vivekxgupta0-colab): runtime ended, not kept |
| rl-p15-w3b-n-s0-B-lr1e-5-rlseed1 | Colab (vivekxgupta0-colab): runtime ended, not kept |
| rl-p15-w3b-n-s0-B-lr1e-5-rlseed2 | Colab (rl_lane_p15b): runtime ended, not kept |
| rl-p15-w3c-n-s0-C-lr3e-5 | Azure ML blob store (aml7): recoverable, steps [300, 600, 900, 1200, 1475, 1500] |
| rl-p15-w3c-n-s1-A-lr3e-5 | Azure ML blob store (aml3): recoverable, steps [300, 600, 900, 1200, 1475, 1500] |
| rl-p15-w3c-n-s1-C-lr3e-5 | Azure ML blob store (aml8): recoverable, steps [300, 600, 900, 1200, 1475, 1500] |
| rl-p15-w3c-n-s2-A-lr3e-5 | Azure ML blob store (aml4): recoverable, steps [300, 600, 900, 1200, 1475, 1500] |
| rl-p15-w3c-n-s2-C-lr3e-5 | Azure ML blob store (aml9): recoverable, steps [300, 600, 900, 1200] |
| p15-w4-sft-n-s0-B-lr3e-5 | Azure ML lane (aml13): no model file synced, not kept |
| p15-w4-sft-n-s0-C-lr3e-5 | Azure ML lane (aml13): no model file synced, not kept |
| p15-w4-sft-n-s1-B-lr3e-5 | Azure ML lane (aml13): no model file synced, not kept |
| rl-p15-w5-n-s0-A-lr3e-5-k4 | Azure ML blob store (aml24): recoverable, steps [275, 300] |
| rl-p15-w5-n-s0-B-lr1e-5-k4 | Azure ML blob store (aml25): recoverable, steps [275, 300] |
| rl-p15-w5-n-s1-A-lr3e-5-k4 | Azure ML blob store (aml5): recoverable, steps [275, 300] |
| rl-p15-w5-n-s1-B-lr1e-5-k4 | Azure ML blob store (aml5): recoverable, steps [275, 300] |
| rl-p15-w6-n-s5-D-lr3e-5 | Azure ML blob store (aml21): recoverable, steps [275, 300] |
| rl-p15-w7-s-A-lr3e-5 | Azure ML blob store (aml22): recoverable, steps [300, 600, 900, 1200, 1475, 1500] |
| rl-p15-w7-s-B-lr1e-5 | Azure ML blob store (aml23): recoverable, steps [300, 600, 900, 1200, 1475, 1500] |
| rl-p15-w7-s-C-lr3e-5 | Azure ML blob store (aml26): recoverable, steps [300, 600, 900, 1200, 1475, 1500] |
| rl-p15-w7-s-D-lr3e-5 | Azure ML blob store (aml27): recoverable, steps [300, 600, 900, 1200, 1475, 1500] |
