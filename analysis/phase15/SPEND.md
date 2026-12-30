# Phase 1.5 spend ledger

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

Rates: NC24ads_A100_v4 southeastasia Spot $0.9703/h, NC4as_T4_v3 centralindia Spot $0.1642/h, NC4as_T4_v3 southcentralus Low Priority $0.1260/h, NC4as_T4_v3 southcentralus Spot $0.1790/h.

Cap: prompt: Azure <= $80 without asking; lifted by A6 (the human: cost is no issue).
