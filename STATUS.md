# Phase 1 status

Updated: 2026-12-21 22:53 (Asia/Kolkata)

## Done since last update

- Read the experimental brief and created a local Stage 0 Kaggle smoke harness.
- Verified Kaggle CLI metadata and T4 accelerator identifier against current documentation.
- Confirmed this machine has no usable local GPU. Installed Kaggle CLI 2.2.5 in a local virtual environment.
- Created the public GitHub repository `DisturbedCrow/cooldown-rl-phase1` for pinned-SHA kernel delivery.
- Found that the brief's token-throughput targets imply longer runs than its budget table (see `STAGE0_REPORT.md`).
- Both supplied Kaggle access tokens authenticated successfully; the human confirmed both accounts are phone verified.
- Both smoke kernels completed with two Tesla T4 GPUs attached. The Kaggle quota API reports 30 GPU hours per account, resetting 2026-12-26 00:00 UTC.
- The two-segment `kernel_sources` smoke chain completed; the child read the parent's `stage0.json`.
- First model benchmark completed: 10.7k tokens/s nano, 5.2k tokens/s SmolLM2-135M on one T4, below half the brief's targets; larger-batch profiling is required before long runs.
- Larger microbatches improved throughput to 16.4k tokens/s nano and 7.25k tokens/s SmolLM2-135M, with 9.17 GB and 8.59 GB peak allocated memory. Long runs will need more segments and quota weeks than the brief estimated.

## Running now (kernel ids, account, ETA)

`gvivek008/cooldown-phase1-stage0-vllm-b` (account `gvivek008`), vLLM 0.35.0 fp16 generation probe on T4; queued, ETA pending Kaggle scheduling.

## Blocked

- vLLM operation, maximum session runtime, and per-account concurrency remain unmeasured.

## Needs human decision

None.

## Quota used per account this week

At last check: `vivekgupta008` used 0.01 / 30.00 GPU h, `gvivek008` used 0.01 / 30.00 GPU h. Refresh 2026-12-26 00:00 UTC.

## Next 48 h

- Pull the current benchmark output, decide whether the training budget fits, then test vLLM installation and generation on T4.
