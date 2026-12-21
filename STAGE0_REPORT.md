# Stage 0 report — in progress

The live Kaggle checks have not run. No throughput, quota, runtime, or vLLM claim is established yet.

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
