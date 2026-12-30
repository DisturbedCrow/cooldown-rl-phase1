# Phase 1.5 checkpoint inventory

Source: `results/phase15/hub_inventory.json` (`python -m analysis.phase15.hub_check`), against the public repo `vivek008g/cooldown-rl-phase1-ckpts`.

| kind | where the model is | runs |
| --- | --- | --- |
| pretrain | Hub | 28 |
| rl | Azure ML blob store: recoverable | 33 |
| rl | Colab: not kept | 7 |
| rl | Hub | 43 |
| rl | Kaggle lane, drop_checkpoints: not kept | 6 |
| sft | Azure ML lane: not kept | 9 |
| sft | Hub | 41 |
| sft | Kaggle lane, drop_checkpoints: not kept | 41 |

## Not on the Hub

| run | where |
| --- | --- |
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
| p15-w2x-n-s0-B-lr2e-4 | Kaggle lane, drop_checkpoints (A15): not kept |
| p15-w2x-n-s0-B-lr3e-4 | Azure ML lane (aml11): no model file synced, not kept |
| p15-w2x-n-s0-C-lr2e-4 | Kaggle lane, drop_checkpoints (A15): not kept |
| p15-w2x-n-s0-C-lr3e-4 | Azure ML lane (aml11): no model file synced, not kept |
| p15-w2x-n-s1-B-lr2e-4 | Kaggle lane, drop_checkpoints (A15): not kept |
| p15-w2x-n-s1-B-lr3e-4 | Azure ML lane (aml11): no model file synced, not kept |
| p15-w2x-n-s1-C-lr2e-4 | Kaggle lane, drop_checkpoints (A15): not kept |
| p15-w2x-n-s1-C-lr3e-4 | Azure ML lane (aml12): no model file synced, not kept |
| p15-w2x-n-s2-B-lr2e-4 | Kaggle lane, drop_checkpoints (A15): not kept |
| p15-w2x-n-s2-B-lr3e-4 | Azure ML lane (aml12): no model file synced, not kept |
| p15-w2x-n-s2-C-lr2e-4 | Kaggle lane, drop_checkpoints (A15): not kept |
| p15-w2x-n-s2-C-lr3e-4 | Azure ML lane (aml12): no model file synced, not kept |
| rl-p15-w3a-n-s0-B-lr1e-4 | Colab (colab-own-p15e): runtime ended, not kept |
| rl-p15-w3a-n-s0-D-lr1e-4 | Colab (rl_lane_p15c): runtime ended, not kept |
| rl-p15-w3a-n-s1-B-lr1e-4 | Colab (colab-abhinav-p15f): runtime ended, not kept |
| rl-p15-w3a-n-s2-B-lr1e-4 | Azure ML blob store (aml42): recoverable, steps [275, 300] |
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
| rl-p15-w5-n-s0-B-lr3e-5-k4 | Kaggle lane, drop_checkpoints (A15): not kept |
| rl-p15-w5-n-s1-A-lr3e-5-k4 | Azure ML blob store (aml5): recoverable, steps [275, 300] |
| rl-p15-w5-n-s1-B-lr1e-5-k4 | Azure ML blob store (aml5): recoverable, steps [275, 300] |
| rl-p15-w5-n-s1-B-lr3e-5-k4 | Kaggle lane, drop_checkpoints (A15): not kept |
| rl-p15-w6-n-s3-E05-lr1e-5 | Azure ML blob store (aml39): recoverable, steps [275, 300] |
| rl-p15-w6-n-s3-E05-lr3e-5 | Azure ML blob store (aml38): recoverable, steps [275, 300] |
| rl-p15-w6-n-s3-E10-lr3e-5 | Azure ML blob store (aml41): recoverable, steps [275, 300] |
| rl-p15-w6-n-s3-E25-lr1e-5 | Kaggle lane, drop_checkpoints (A15): not kept |
| rl-p15-w6-n-s3-E25-lr3e-5 | Azure ML blob store (aml43): recoverable, steps [275, 300] |
| rl-p15-w6-n-s3-E50-lr1e-5 | Kaggle lane, drop_checkpoints (A15): not kept |
| rl-p15-w6-n-s3-E50-lr3e-5 | Azure ML blob store (aml45): recoverable, steps [275, 300] |
| rl-p15-w6-n-s4-E25-lr1e-5 | Azure ML blob store (aml44): recoverable, steps [275, 300] |
| rl-p15-w6-n-s4-E25-lr3e-5 | Kaggle lane, drop_checkpoints (A15): not kept |
| rl-p15-w6-n-s4-E50-lr1e-5 | Azure ML blob store (aml47): recoverable, steps [275, 300] |
| rl-p15-w6-n-s4-E50-lr3e-5 | Kaggle lane, drop_checkpoints (A15): not kept |
| rl-p15-w6-n-s5-E05-lr3e-5 | Azure ML blob store (aml40): recoverable, steps [275, 300] |
| rl-p15-w6-n-s5-E25-lr3e-5 | Azure ML blob store (aml46): recoverable, steps [275, 300] |
| rl-p15-w6m-n-s0-C-lr2.6e-5 | Azure ML blob store (aml48): recoverable, steps [275, 300] |
| rl-p15-w6m-n-s1-C-lr2.6e-5 | Azure ML blob store (aml49): recoverable, steps [275, 300] |
| rl-p15-w6m-n-s2-C-lr2.6e-5 | Azure ML blob store (aml50): recoverable, steps [275, 300] |
| rl-p15-w6m-n-s3-C-lr2.6e-5 | Azure ML blob store (aml51): recoverable, steps [275, 300] |
| rl-p15-w6m-n-s4-C-lr2.6e-5 | Azure ML blob store (aml52): recoverable, steps [275, 300] |
| rl-p15-w6m-n-s5-C-lr2.6e-5 | Azure ML blob store (aml53): recoverable, steps [275, 300] |
| rl-p15-w7-s-A-lr3e-5 | Azure ML blob store (aml22): recoverable, steps [300, 600, 900, 1200, 1475, 1500] |
| rl-p15-w7-s-A-lr3e-5-rlseed1 | Azure ML blob store (aml28): recoverable, steps [300, 600, 900, 1200, 1475, 1500] |
| rl-p15-w7-s-A-lr3e-5-rlseed2 | Azure ML blob store (aml29): recoverable, steps [300, 600, 900, 1200, 1475, 1500] |
| rl-p15-w7-s-B-lr1e-5 | Azure ML blob store (aml23): recoverable, steps [300, 600, 900, 1200, 1475, 1500] |
| rl-p15-w7-s-B-lr1e-5-rlseed1 | Azure ML blob store (aml30): recoverable, steps [300, 600, 900, 1200, 1475, 1500] |
| rl-p15-w7-s-B-lr1e-5-rlseed2 | Azure ML blob store (aml31): recoverable, steps [300, 600, 900, 1200, 1475, 1500] |
| rl-p15-w7-s-C-lr3e-5 | Azure ML blob store (aml26): recoverable, steps [300, 600, 900, 1200, 1475, 1500] |
| rl-p15-w7-s-D-lr3e-5 | Azure ML blob store (aml27): recoverable, steps [300, 600, 900, 1200, 1475, 1500] |
