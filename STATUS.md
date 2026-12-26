# Phase 1 status

Updated: 2026-12-27 00:05 (Asia/Kolkata). Narrative version with figures: [docs/UPDATES.md](docs/UPDATES.md).

## Done since last update

- Stage 0b (Runpod move): `train/benchmark_gpu.py` added unchanged (`d81c8d8`), then fixed (`f0a694b`): delete each run's ~1 GB checkpoint (a 20 GB container disk would fill), skip larger micro-batches after an OOM. CPU test `tests/test_benchmark_gpu.py`.
- Verified on a free Colab T4 before paying: nano mb8 16,597 tok/s baseline (matches Kaggle T4), 25,114 compile; OOM handling and summary work (`results/stage0/colab-t4-verify-benchmark.json`).
- **RTX 4090 benchmark done and pod terminated** (`results/stage0/runpod-bench-rtx-4090.json`, prompt's `bench.sh` verbatim at `a7389f6`): nano best mb32/accum4/compile **176,015 tok/s** (Track N 7.6B tokens = 12.0 GPU-h = **$10.67** at $0.89/h); 135M best mb16/accum8/compile **85,184 tok/s** (Track S 1.0B = 3.3 GPU-h = **$2.90**). A shortened preliminary pass on the same pod agrees within 0.4% on every best row.
- Earlier today: Stage 1 done; LR-sweep rule pre-registered; Kaggle sweep smoke 1 passed; profile kernel done.

## Running now (kernel ids, account, ETA)

- `gvivek008/cooldown-phase1-s2-sweep-smoke` — 10-step GPU smoke of the sweep spec on real data; queued for a T4 x2.
- `vivekgupta008/cooldown-phase1-s0-profile-opts` — fused AdamW / torch.compile profile; queued for a T4 x2 since ~16:00 IST.

## Blocked

- Kaggle T4 x2 queue: both GPU kernels queued (profile for ~1.75 h). Nothing else is blocked.

## Needs human decision

- Approve the A100 80GB PCIe benchmark: $2.09/h on demand (not the ~$1.19 the prompt assumed), ~25 min ≈ $0.90, which takes Step 0 spend to ~$1.31, over the $1 cap.

- None required. Reviewer questions 1-6 are in the Notion page / `docs/UPDATES.md`; question 6 (exploratory SmolLM2 pre- vs post-cooldown RL) is waiting on the human.

## Spend

Runpod: **$0.41 used of the $50 cap** (RTX 4090 benchmark pod `bngn0a62i2ndw4`, ~28 min at $0.89/h; balance $10.00 -> $9.59). Step 0 allowance: $1, $0.59 left.

## Quota used per account this week

`vivekgupta008` 0.00 / 30.00 GPU h, `gvivek008` 0.00 / 30.00 GPU h; refresh 2027-01-02 00:00 UTC.

## Next 48 h

- Smoke green -> launch the LR sweep (lr_sweep_a on gvivek008, lr_sweep_b on vivekgupta008), ~2 h each session.
- Apply the LR rule, write the pick into STAGE2.md, launch 3 seeds x 0.8B tokens of stable training (segmented, ~14 h each).
- Acquire and convert the SmolLM2-135M pre-decay checkpoint for Track S.
