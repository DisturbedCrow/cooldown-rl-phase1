# Stage 0 report — in progress

The live Kaggle checks have not run. No throughput, quota, runtime, or vLLM claim is established yet.

The brief's budget estimates are optimistic relative to its own throughput targets: at 25k tokens/s, 0.8B tokens take 8.9 hours on one T4; at 12k tokens/s, 0.5B tokens take 11.6 hours. These are arithmetic estimates, not measurements. Both fit tightly or not at all within one 11-hour segment once setup and evaluation are included, so resumable segments are required.

| Check | Status |
| --- | --- |
| Actual T4 attachment | Both accounts: two Tesla T4s, 15,360 MiB each, PyTorch reports two GPUs. |
| 50M and 135M fp16 tokens/s | First full-step benchmark: 10,720 and 5,209 tokens/s on one T4 at microbatch 2 × 1024. Both are under half the brief's targets; larger-batch profile pending. |
| Peak memory | First full-step benchmark: 2.35 GB (nano) and 3.11 GB (135M) allocated; larger-batch profile pending. |
| Quota and concurrency per account | CLI `kaggle quota` returned 30.00 GPU h and 20.00 TPU h per account; next refresh 2026-12-26 00:00 UTC. Concurrent-kernel limit pending. |
| Maximum observed runtime | Pending live run |
| Two-segment kernel_sources chain | Passed: child found exactly one parent `stage0.json` in `/kaggle/input`. |
| vLLM on T4 | Current vLLM docs list T4 (sm75) as supported; live install and generation test pending. |

The first private smoke kernel completed at code SHA `e51d76a806db3fce72a913c4bf0e0e0ba78473c6`. Its test matmul took 0.334 s for 20 iterations and peak allocated memory was 0.025 GB. The second completed at SHA `a9cf6a95d0abc80b3c5b8323bd543521c9960aac`, with 0.213 s and 0.025 GB. These are hardware and pinned-clone checks, **not** model-training throughput measurements.

The first run cloned the repository under `/kaggle/working`, causing its source files to be included in downloaded outputs. The subsequent kernel uses `/kaggle/temp` for the clone.

The chained child `vivekgupta008/cooldown-phase1-stage0-chain-a2` completed at SHA `2b2d3d59a61fc6c5660e92786752d20f2a3c8aa7` and found one parent output. It produced only `stage0.json` plus the Kaggle log. Its `parent_ids` value is `src` because the first smoke script recorded its filename stem; the presence and successful parse of the parent JSON establishes that `kernel_sources` worked.

The current [vLLM GPU requirements](https://docs.vllm.ai/en/latest/getting_started/installation/gpu/) explicitly include T4. This is documentation support, not proof that the Kaggle image can install and run our chosen vLLM version.

The first training benchmark used `transformers==4.57.6`, PyTorch 2.11.0+cu130, fp16 autocast, GradScaler, AdamW, gradient checkpointing, context 1024, three timed steps after one warmup step. Nano is 49.6M non-embedding and 81.0M total parameters; SmolLM2 shape is 134.5M total. At those measured rates, 0.8B tokens would take 20.7 h per nano seed and 0.5B tokens would take 26.7 h for 135M on one T4, excluding all evaluation and setup. These are short-sample extrapolations, so the next profile uses larger microbatches and 20 timed steps without gradient checkpointing.

## What would change my mind

A green two-segment Kaggle run with the specified T4 shape and measured throughput would establish that the execution plan is viable.
