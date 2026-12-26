# GRPO T4 smoke (Colab, 2026-12-26 23:06–23:52 UTC), code b0bfef4

Transcribed from `/content/rl_smoke/step_time.md` written by `python -m rl.smoke --out /content/rl_smoke` on a Colab
Tesla T4 (15,360 MiB). The Kaggle copy (`vivekgupta008/cooldown-phase1-rl-smoke`) was still queued, so the same
module ran on Colab; Colab outputs cannot be fetched from this machine, so the table is copied verbatim.

Smoke: HuggingFaceTB/SmolLM2-135M 3-shot on a fixed uncalibrated task mix, 10 steps at lr 1e-05; timing and memory
only, not an RL result. Each step is the full recipe: 64 prompts × group 8 = 512 rollouts, ≤ 256 new tokens, T = 1,
fp16 autocast + GradScaler.

| backend | ok | steps | generate s | train s | sync s | step s | gen tok/s | peak alloc GB | peak used GB | eval s | projected 300-step h |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| hf | yes | 10 | 126.3 | 30.6 | 0.00 | 156.9 | 981 | 8.12 | 8.74 | 144.5, 144.2 | 17.24 |
| vllm | yes | 10 | 35.1 | 25.4 | 0.05 | 60.6 | 3546 | 7.99 | 14.54 | 47.7, 48.3 | 6.43 |

Seconds are means over steps 2..N (step 1 is warm-up). Projection = steady step time × 300 + 13 evals scaled to 512
problems; it is an estimate, not a measurement. Whole phases: hf 1,910.7 s, vllm 793.2 s (from each run's
segment.json). The hf phase logged one recovered CUDA allocation failure (402 MB requested with 369 MB free); the run
finished all 10 steps. The vLLM weight sync after every optimizer step works (0.05 s per step).

**Decision for Stage 4:** the vllm backend (2.6× faster per step), the same for every arm. One 300-step run of the
135M model ≈ 6.4 T4-hours (estimate); the 50M Track N model is smaller, to be measured on its first real run.
