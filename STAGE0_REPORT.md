# Stage 0 report — in progress

The live Kaggle checks have not run. No throughput, quota, runtime, or vLLM claim is established yet.

The brief's budget estimates are optimistic relative to its own throughput targets: at 25k tokens/s, 0.8B tokens take 8.9 hours on one T4; at 12k tokens/s, 0.5B tokens take 11.6 hours. These are arithmetic estimates, not measurements. Both fit tightly or not at all within one 11-hour segment once setup and evaluation are included, so resumable segments are required.

| Check | Status |
| --- | --- |
| Actual T4 attachment | Pending live smoke kernel |
| 50M and 135M fp16 tokens/s | Pending model implementation and GPU benchmark |
| Peak memory | Pending live benchmark |
| Quota and concurrency per account | Pending account access |
| Maximum observed runtime | Pending live run |
| Two-segment kernel_sources chain | Pending live run |
| vLLM on T4 | Pending live run |

## What would change my mind

A green two-segment Kaggle run with the specified T4 shape and measured throughput would establish that the execution plan is viable.
