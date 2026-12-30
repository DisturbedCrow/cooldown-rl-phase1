# Phase 1.5 spend ledger

Computed 2026-12-30 10:16 IST by `python -m analysis.phase15.spend` (`results/phase15/spend/ledger.json`). GPU time attributed to each wave from the queue log (Azure VMs; the A100's hour split among the jobs sharing it) and from Azure ML lane run times (upper bound: includes preempted spells), priced at Azure retail Spot / Low Priority rates (prices API, cached in `prices.json`). Kaggle and Colab lanes: $0.

| wave | A100 h | T4 VM h | T4 Azure ML h | ≈ USD |
| --- | --- | --- | --- | --- |
| probe | 0.3 | 0.0 | 0.0 | 0.29 |
| w0 | 0.1 | 0.0 | 0.0 | 0.12 |
| w1 | 7.7 | 0.0 | 0.0 | 7.51 |
| w1b | 0.8 | 0.0 | 0.0 | 0.75 |
| w1c | 0.1 | 0.0 | 0.0 | 0.05 |
| w2 | 0.2 | 1.6 | 0.0 | 0.45 |
| w2x | 0.0 | 0.0 | 2.3 | 0.29 |
| w2y | 0.0 | 2.5 | 0.0 | 0.42 |
| w3a | 0.9 | 5.1 | 4.5 | 2.29 |
| w3b | 0.7 | 1.3 | 0.0 | 0.88 |
| w3c | 0.0 | 25.2 | 31.3 | 8.26 |
| w4 | 0.2 | 2.0 | 1.6 | 0.75 |
| w5 | 0.0 | 9.9 | 9.7 | 2.92 |
| w6 | 9.4 | 46.5 | 11.6 | 18.60 |
| w6e (A27) | 4.9 | 18.5 | 12.7 | 9.54 |
| w7 | 7.9 | 4.0 | 83.8 | 18.93 |
| **total** | 33.2 | 116.4 | 157.6 | **72.06** |

Rates: NC24ads_A100_v4 southeastasia Spot $0.9703/h, NC4as_T4_v3 centralindia Spot $0.1642/h, NC4as_T4_v3 southcentralus Low Priority $0.1260/h, NC4as_T4_v3 southcentralus Spot $0.1790/h.

## Billed (Azure Cost Management, ActualCost, queried 2026-12-30 10:16 IST)

| resource group | billed (INR) | ≈ USD |
| --- | --- | --- |
| rg-cooldown-rl-ci | 1562 | 16.82 |
| rg-cooldown-rl-scus | 4024 | 43.31 |
| rg-cooldown-rl-sea | 3706 | 39.89 |
| **total since 2026-12-28** | **9293** | **100.02** |

USD from INR at the retail API's own ratio (92.91 INR per USD). Billed includes disks, IPs, idle VM time, Azure ML storage and load balancer, lags by up to a day, and its first day includes Phase 1's Azure runs; so billed − attributed is not all Phase 1.5 overhead.

Cap: prompt: Azure <= $80 without asking; lifted by A6 (the human: cost is no issue).
