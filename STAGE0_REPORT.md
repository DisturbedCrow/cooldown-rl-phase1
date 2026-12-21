# Stage 0 report — in progress

The live Kaggle checks have not run. No throughput, quota, runtime, or vLLM claim is established yet.

The brief's budget estimates are optimistic relative to its own throughput targets: at 25k tokens/s, 0.8B tokens take 8.9 hours on one T4; at 12k tokens/s, 0.5B tokens take 11.6 hours. These are arithmetic estimates, not measurements. Both fit tightly or not at all within one 11-hour segment once setup and evaluation are included, so resumable segments are required.

| Check | Status |
| --- | --- |
| Actual T4 attachment | Both accounts: two Tesla T4s, 15,360 MiB each, PyTorch reports two GPUs. |
| 50M and 135M fp16 tokens/s | Pending model implementation and GPU benchmark |
| Peak memory | Pending live benchmark |
| Quota and concurrency per account | CLI `kaggle quota` returned 30.00 GPU h and 20.00 TPU h per account; next refresh 2026-12-26 00:00 UTC. Concurrent-kernel limit pending. |
| Maximum observed runtime | Pending live run |
| Two-segment kernel_sources chain | Pending live run |
| vLLM on T4 | Pending live run |

The first private smoke kernel completed at code SHA `e51d76a806db3fce72a913c4bf0e0e0ba78473c6`. Its test matmul took 0.334 s for 20 iterations and peak allocated memory was 0.025 GB. The second completed at SHA `a9cf6a95d0abc80b3c5b8323bd543521c9960aac`, with 0.213 s and 0.025 GB. These are hardware and pinned-clone checks, **not** model-training throughput measurements.

The first run cloned the repository under `/kaggle/working`, causing its source files to be included in downloaded outputs. The subsequent kernel uses `/kaggle/temp` for the clone.

## What would change my mind

A green two-segment Kaggle run with the specified T4 shape and measured throughput would establish that the execution plan is viable.
