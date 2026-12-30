# 11. Noise, hardware, checkpoints and spend

## Noise and hardware checks

- **G6 / R7 (hardware and RL-seed replicates):** see the decision log (page 4a, entry “R7”) and docs/PHASE15.md's verdict table (page 5).
- **SFT data-order seed (A32.5, Track N, SFT LR 1e-4):** matched-norm B − C with SFT seed 0 → 1: pretraining seed 0: +0.0050 → +0.0048; pretraining seed 1: +0.0059 → +0.0055; pretraining seed 2: +0.0046 → +0.0028 (mean |difference| 0.0008).
- **GPU type:** one Track S SFT run repeated on an A100 and a T4 (`results/phase15_gpu_check/`); see [configs/phase15/PREREG.md](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/configs/phase15/PREREG.md)'s 14:36 engineering note (page 3).
- **Where each run ran:** Azure Spot T4 VMs, one Azure A100, Azure ML low-priority T4 lanes, Kaggle T4s, Colab T4s. B and C of one seed mostly share a platform; the run table (pages 13–14) lists every run's wave.

## Open decisions for the human (STATUS)

*From [docs/PHASE15.md](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/docs/PHASE15.md), section “Open decisions for the human (STATUS)”.*


(made provisionally overnight; reversible)

1. **W7 task set (A20).** R4's harder Track S set failed its `B_S` pass@1 ≤ 0.70 check on every R4 choice, so per the X1 precedent it was stopped; W7 runs on the **main Track S config**. RL seeds 1–2: **restored by your answer (A24)**. Still open: the main-config choice itself (the alternative is no W7 RL, "not run (R4)", as W4).
2. **Checkpoints not on the Hub (W8): DECIDED — you said yes (16:10) to a short-lived read-only SAS.** 33 RL runs that ran on Azure ML lanes had their checkpoints only in the workspace blob store (116 folders, 48.3 GB without `trainer_state.pt`). A container SAS (read only, HTTPS only, expires 22:10 IST) was written straight into a file on crl-t4-01 (same region as the blob store; never printed or committed); `tools/p15_blob_to_hub_vm.py` copies each run to `runs/<run>/checkpoints/` on the Hub (sizes checked, one commit per run) from the manifest of `tools/p15_blob_manifest.py`. First pass started 16:13 (≈ 80 MB/s); A33.1's six lanes follow when they finish (`runs/watch/blob2hub_a33.sh`), then the SAS file is deleted on the VM. `HUB.md` is regenerated in the final rebuild.

*Included unchanged from [analysis/phase15/SPEND.md](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/phase15/SPEND.md) (generated; do not edit here).*


Computed 2026-12-30 18:36 IST by `python -m analysis.phase15.spend` (`results/phase15/spend/ledger.json`). GPU time attributed to each wave from the queue log (Azure VMs; the A100's hour split among the jobs sharing it) and from Azure ML lane run times (upper bound: includes preempted spells), priced at Azure retail Spot / Low Priority rates (prices API, cached in `prices.json`). Kaggle and Colab lanes: $0.

| wave | A100 h | T4 VM h | T4 Azure ML h | ≈ USD |
| --- | --- | --- | --- | --- |
| probe | 0.5 | 0.0 | 0.0 | 0.47 |
| w0 | 0.1 | 0.0 | 0.0 | 0.12 |
| w1 | 7.7 | 0.0 | 0.0 | 7.51 |
| w1b | 0.8 | 0.0 | 0.0 | 0.75 |
| w1c | 0.1 | 1.0 | 0.0 | 0.23 |
| w2 | 0.2 | 1.6 | 0.0 | 0.45 |
| w2x | 0.0 | 4.8 | 2.3 | 1.12 |
| w2y | 0.0 | 2.5 | 0.0 | 0.42 |
| w3a | 0.9 | 5.1 | 4.5 | 2.29 |
| w3b | 0.7 | 1.3 | 0.0 | 0.88 |
| w3c | 0.0 | 25.2 | 31.3 | 8.26 |
| w4 | 0.2 | 2.0 | 1.6 | 0.75 |
| w5 | 0.0 | 9.9 | 9.7 | 2.92 |
| w6 | 9.4 | 54.4 | 11.6 | 19.96 |
| w6e (A27) | 5.7 | 18.8 | 15.0 | 10.66 |
| w6m | 0.0 | 0.0 | 16.9 | 2.13 |
| w7 | 10.1 | 9.2 | 86.6 | 22.37 |
| **total** | 36.4 | 135.8 | 179.6 | **81.29** |

Rates: `NC24ads_A100_v4` southeastasia Spot $0.9703/h, `NC4as_T4_v3` centralindia Spot $0.1642/h, `NC4as_T4_v3` southcentralus Low Priority $0.1260/h, `NC4as_T4_v3` southcentralus Spot $0.1790/h.

Cap: prompt: Azure <= $80 without asking; lifted by A6 (the human: cost is no issue).

![Spend by wave: ≈ $81.29 attributed in total](https://raw.githubusercontent.com/DisturbedCrow/cooldown-rl-phase1/master/analysis/phase15/fig/review/17_spend_by_wave.png)

*From the queue log and Azure ML run times (analysis/phase15/spend.py).* Data: `results/phase15/spend/ledger.json`. Script: [`analysis/phase15/review_figs.py`](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/phase15/review_figs.py).

*Included unchanged from [analysis/phase15/HUB.md](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/phase15/HUB.md) (generated; do not edit here).*


Source: `results/phase15/hub_inventory.json` (`python -m analysis.phase15.hub_check`), against the public repo `vivek008g/cooldown-rl-phase1-ckpts`.

| kind | where the model is | runs |
| --- | --- | --- |
| pretrain | Hub | 28 |
| rl | Colab: not kept | 7 |
| rl | Hub | 88 |
| rl | Kaggle lane, `drop_checkpoints`: not kept | 6 |
| sft | Azure ML lane: not kept | 9 |
| sft | Hub | 41 |
| sft | Kaggle lane, `drop_checkpoints`: not kept | 41 |

## Not on the Hub

| run | where |
| --- | --- |
| p15-w2-n-s0-A-lr1e-4 | Kaggle lane, `drop_checkpoints` (A15): not kept |
| p15-w2-n-s0-A-lr1e-5 | Kaggle lane, `drop_checkpoints` (A15): not kept |
| p15-w2-n-s0-A-lr3e-5 | Kaggle lane, `drop_checkpoints` (A15): not kept |
| p15-w2-n-s0-B-lr1e-4 | Kaggle lane, `drop_checkpoints` (A15): not kept |
| p15-w2-n-s0-B-lr1e-5 | Kaggle lane, `drop_checkpoints` (A15): not kept |
| p15-w2-n-s0-B-lr3e-5 | Kaggle lane, `drop_checkpoints` (A15): not kept |
| p15-w2-n-s0-C-lr1e-4 | Kaggle lane, `drop_checkpoints` (A15): not kept |
| p15-w2-n-s0-C-lr1e-5 | Kaggle lane, `drop_checkpoints` (A15): not kept |
| p15-w2-n-s0-C-lr3e-5 | Kaggle lane, `drop_checkpoints` (A15): not kept |
| p15-w2-n-s0-D-lr1e-4 | Kaggle lane, `drop_checkpoints` (A15): not kept |
| p15-w2-n-s0-D-lr1e-5 | Kaggle lane, `drop_checkpoints` (A15): not kept |
| p15-w2-n-s0-D-lr3e-5 | Kaggle lane, `drop_checkpoints` (A15): not kept |
| p15-w2-n-s1-A-lr1e-4 | Kaggle lane, `drop_checkpoints` (A15): not kept |
| p15-w2-n-s1-A-lr1e-5 | Kaggle lane, `drop_checkpoints` (A15): not kept |
| p15-w2-n-s1-A-lr3e-5 | Kaggle lane, `drop_checkpoints` (A15): not kept |
| p15-w2-n-s1-B-lr1e-4 | Kaggle lane, `drop_checkpoints` (A15): not kept |
| p15-w2-n-s1-B-lr1e-5 | Kaggle lane, `drop_checkpoints` (A15): not kept |
| p15-w2-n-s1-B-lr3e-5 | Kaggle lane, `drop_checkpoints` (A15): not kept |
| p15-w2-n-s1-C-lr1e-4 | Kaggle lane, `drop_checkpoints` (A15): not kept |
| p15-w2-n-s1-C-lr1e-5 | Kaggle lane, `drop_checkpoints` (A15): not kept |
| p15-w2-n-s1-C-lr3e-5 | Kaggle lane, `drop_checkpoints` (A15): not kept |
| p15-w2-n-s1-D-lr1e-4 | Kaggle lane, `drop_checkpoints` (A15): not kept |
| p15-w2-n-s1-D-lr1e-5 | Kaggle lane, `drop_checkpoints` (A15): not kept |
| p15-w2-n-s1-D-lr3e-5 | Kaggle lane, `drop_checkpoints` (A15): not kept |
| p15-w2-n-s2-A-lr1e-5 | Kaggle lane, `drop_checkpoints` (A15): not kept |
| p15-w2-n-s2-A-lr3e-5 | Kaggle lane, `drop_checkpoints` (A15): not kept |
| p15-w2-n-s2-B-lr1e-4 | Kaggle lane, `drop_checkpoints` (A15): not kept |
| p15-w2-n-s2-B-lr1e-5 | Kaggle lane, `drop_checkpoints` (A15): not kept |
| p15-w2-n-s2-B-lr3e-5 | Kaggle lane, `drop_checkpoints` (A15): not kept |
| p15-w2-n-s2-C-lr1e-4 | Kaggle lane, `drop_checkpoints` (A15): not kept |
| p15-w2-n-s2-C-lr1e-5 | Kaggle lane, `drop_checkpoints` (A15): not kept |
| p15-w2-n-s2-C-lr3e-5 | Kaggle lane, `drop_checkpoints` (A15): not kept |
| p15-w2-n-s2-D-lr1e-4 | Kaggle lane, `drop_checkpoints` (A15): not kept |
| p15-w2-n-s2-D-lr1e-5 | Kaggle lane, `drop_checkpoints` (A15): not kept |
| p15-w2-n-s2-D-lr3e-5 | Kaggle lane, `drop_checkpoints` (A15): not kept |
| p15-w2x-n-s0-B-lr2e-4 | Kaggle lane, `drop_checkpoints` (A15): not kept |
| p15-w2x-n-s0-B-lr3e-4 | Azure ML lane (aml11): no model file synced, not kept |
| p15-w2x-n-s0-C-lr2e-4 | Kaggle lane, `drop_checkpoints` (A15): not kept |
| p15-w2x-n-s0-C-lr3e-4 | Azure ML lane (aml11): no model file synced, not kept |
| p15-w2x-n-s1-B-lr2e-4 | Kaggle lane, `drop_checkpoints` (A15): not kept |
| p15-w2x-n-s1-B-lr3e-4 | Azure ML lane (aml11): no model file synced, not kept |
| p15-w2x-n-s1-C-lr2e-4 | Kaggle lane, `drop_checkpoints` (A15): not kept |
| p15-w2x-n-s1-C-lr3e-4 | Azure ML lane (aml12): no model file synced, not kept |
| p15-w2x-n-s2-B-lr2e-4 | Kaggle lane, `drop_checkpoints` (A15): not kept |
| p15-w2x-n-s2-B-lr3e-4 | Azure ML lane (aml12): no model file synced, not kept |
| p15-w2x-n-s2-C-lr2e-4 | Kaggle lane, `drop_checkpoints` (A15): not kept |
| p15-w2x-n-s2-C-lr3e-4 | Azure ML lane (aml12): no model file synced, not kept |
| rl-p15-w3a-n-s0-B-lr1e-4 | Colab (colab-own-p15e): runtime ended, not kept |
| rl-p15-w3a-n-s0-D-lr1e-4 | Colab (`rl_lane_p15c`): runtime ended, not kept |
| rl-p15-w3a-n-s1-B-lr1e-4 | Colab (colab-abhinav-p15f): runtime ended, not kept |
| rl-p15-w3a-n-s2-D-lr1e-4 | Colab (guptarekha-colab): runtime ended, not kept |
| rl-p15-w3b-n-s0-A-lr3e-5-rlseed2 | Colab (vivekxgupta0-colab): runtime ended, not kept |
| rl-p15-w3b-n-s0-B-lr1e-5-rlseed1 | Colab (vivekxgupta0-colab): runtime ended, not kept |
| rl-p15-w3b-n-s0-B-lr1e-5-rlseed2 | Colab (`rl_lane_p15b`): runtime ended, not kept |
| p15-w4-sft-n-s0-B-lr3e-5 | Azure ML lane (aml13): no model file synced, not kept |
| p15-w4-sft-n-s0-C-lr3e-5 | Azure ML lane (aml13): no model file synced, not kept |
| p15-w4-sft-n-s1-B-lr3e-5 | Azure ML lane (aml13): no model file synced, not kept |
| rl-p15-w5-n-s0-B-lr3e-5-k4 | Kaggle lane, `drop_checkpoints` (A15): not kept |
| rl-p15-w5-n-s1-B-lr3e-5-k4 | Kaggle lane, `drop_checkpoints` (A15): not kept |
| rl-p15-w6-n-s3-E25-lr1e-5 | Kaggle lane, `drop_checkpoints` (A15): not kept |
| rl-p15-w6-n-s3-E50-lr1e-5 | Kaggle lane, `drop_checkpoints` (A15): not kept |
| rl-p15-w6-n-s4-E25-lr3e-5 | Kaggle lane, `drop_checkpoints` (A15): not kept |
| rl-p15-w6-n-s4-E50-lr3e-5 | Kaggle lane, `drop_checkpoints` (A15): not kept |
