# Stage 0b — benchmark on a rented GPU and the Track N hardware decision

Date: 2026-12-26/27. Script: `train/benchmark_gpu.py` (provided, added unchanged in `d81c8d8`; fixed in `f0a694b`, see
Deviations). Pod script: `runpod/bench.sh` (the prompt's text verbatim, `a7389f6`). Raw: `results/stage0/runpod-bench-rtx-4090.json`,
`results/stage0/colab-t4-verify-benchmark.json`. Figures: `python3 analysis/figures.py`.

Method: the real training loop (`train.pretrain`) on random tokens, 131,072 tokens per optimizer step
(micro-batch × accumulation × 1,024), each configuration in its own process, 30 optimizer steps, median tokens/s over
steps 11–30. `compile` = fused AdamW + `torch.compile`. fp16 autocast + GradScaler everywhere (no numerics change).

## Verification before paying (Colab, free Tesla T4)

| Shape | mb × accum | Variant | tok/s | Peak GB |
| --- | --- | --- | ---: | ---: |
| nano_50m | 8 × 16 | baseline | 16,597 | 9.5 |
| nano_50m | 8 × 16 | compile | 25,114 | 5.9 |
| nano_50m | 64 × 2 | baseline / compile | OOM | — |
| smollm2_135m | 8 × 16 | baseline | OOM | — |
| smollm2_135m | 8 × 16 | compile | 11,951 | 10.1 |
| smollm2_135m | 64 × 2 | compile | OOM | — |

The nano baseline matches the Kaggle T4 measurements (16,085–16,485 tok/s), so the script measures what Stage 0
measured. OOM rows were recorded and larger micro-batches skipped; the summary printed; checkpoints were deleted
(348 MB disk after the run).

## RTX 4090 (Runpod, $0.89/h on demand, `runpod/pytorch:3.1.1-cu1300-torch280-ubuntu2404`, torch 2.8.0+cu129)

![RTX 4090 throughput](fig/stage0b_rtx4090.png)

| Shape | mb × accum | Variant | tok/s | Peak GB |
| --- | --- | --- | ---: | ---: |
| nano_50m | 8 × 16 | baseline | 98,841 | 9.5 |
| nano_50m | 8 × 16 | compile | 166,555 | 5.9 |
| nano_50m | 16 × 8 | baseline | 96,054 | 17.4 |
| nano_50m | 16 × 8 | compile | 171,402 | 10.2 |
| nano_50m | 32 × 4 | baseline | OOM | — |
| nano_50m | 32 × 4 | compile | **176,015** | 18.9 |
| nano_50m | 64 × 2 | compile | OOM | — |
| nano_50m | 64, 128 baseline; 128 compile | — | skipped (smaller size OOM) | — |
| smollm2_135m | 4 × 32 | baseline | 42,117 | 9.2 |
| smollm2_135m | 4 × 32 | compile | 73,162 | 6.3 |
| smollm2_135m | 8 × 16 | baseline | 51,619 | 15.8 |
| smollm2_135m | 8 × 16 | compile | 80,365 | 10.1 |
| smollm2_135m | 16 × 8 | baseline | OOM | — |
| smollm2_135m | 16 × 8 | compile | **85,184** | 17.6 |
| smollm2_135m | 32 × 4 | compile | OOM | — |
| smollm2_135m | 32, 64 baseline; 64 compile | — | skipped (smaller size OOM) | — |

Repeatability: a shortened pass on the same pod (12 steps, median from step 6) agreed within 0.4% on every best
configuration (e.g. nano mb32 compile 175,376 vs 176,015).

## Cost per track

![GPU-hours per track](fig/stage0b_track_hours.png)

| Track | Best config (4090) | tok/s | Tokens per $ | Tokens | GPU-hours | Cost |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| N (nano) | mb 32 × accum 4, compile | 176,015 | 712M | 7.6B | 12.0 | $10.67 |
| S (135M) | mb 16 × accum 8, compile | 85,184 | 345M | 1.0B | 3.3 | $2.90 |

Wall-clock for Track N with the sweep on one pod, then one pod per seed: sweep 4 × 0.1B ≈ 40 min; then per seed the
stable run (0.8B; 0.7B for seed 0, which resumes its sweep run) plus 8 arms × 0.2B ≈ 3.8 h. About **4.5–5 hours**
end to end with 3 seed pods in parallel, before evaluation and startup overheads. Every job pays a 60–90 s
`torch.compile` warm-up at start (19 jobs ≈ 25 min ≈ $0.40 in total).

## Decision

**Rule (from the prompt):** prefer the card with better tokens per dollar unless the other saves more than 6 h of
wall-clock for under $10 extra; take `compile` only if it is ≥ 15% faster than baseline on the same card and did not error.

- **A100 80GB PCIe not benchmarked** (pending approval: $2.09/h, ≈ $0.90). The rule makes the measurement unable to change
  the decision unless the A100 is extreme: to beat the 4090 on tokens per dollar it would need ≥ 413,000 tok/s
  (2.35× the 4090), and since the whole Track N wall-clock on 4090s is about 4.5–5 h, no card can save more than 6 h.
  **Recommendation: skip the A100 benchmark** and save its $0.90; the 4090 wins under the rule either way, unless the
  A100 is ≥ 2.35× faster on a 50M model, which is not plausible from its fp16 peak (≈ 1.9× a 4090 on paper).
- **Compile:** +69% (nano mb8, 166,555 vs 98,841; +78% at mb16) and +56–74% (135M) on the 4090, no errors, and less memory → **taken**.
- **Track N: RTX 4090, micro-batch 32, accumulation 4, `fused_adamw=True`, `compile=True`** for every run (sweep, stable,
  arms). Peak memory 18.9 of 24 GB.
- **Track S: RTX 4090, micro-batch 16, accumulation 8, compile** — $2.90 for both branches instead of ≈ 23 T4-hours of the
  free Kaggle quota, which is reserved for GRPO; Kaggle's T4 × 2 queue also waited 2–4 hours per kernel on 2026-12-26.
  This is a paid launch and waits for the human's go with the rest of `runpod/PLAN.md`.

## Deviations

- The provided `train/benchmark_gpu.py` was committed unchanged, then fixed in a separate commit: unchanged, every
  configuration left its ~1 GB (nano) / ~1.6 GB (135M) checkpoint on disk, which would fill the prescribed 20 GB container
  disk partway through; and its OOM `break` left only the variant loop, so it kept trying larger micro-batches.
- The first 4090 pass used 12 steps instead of the script's 30; the official numbers are the rerun with the prompt's
  exact `bench.sh`. The pod ran ≈ 28 minutes for both passes: **$0.41** (balance $10.00 → $9.59), pod terminated.
- The 2026 Runpod console has no Community/Secure Cloud choice for this flow, only one on-demand price per GPU.

## What would change my mind

Real-data throughput on the 4090. The benchmark uses random tokens; on Kaggle, reading the training stream from the input
mount halved throughput (7.5k vs 16.5k tok/s). The first 10 minutes of the first sweep job will show the tokens/s with
data read from the pod's local disk; if it is more than 15% below 176k, data loading — not the GPU — sets the cost, and
the plan's hours scale up accordingly.
