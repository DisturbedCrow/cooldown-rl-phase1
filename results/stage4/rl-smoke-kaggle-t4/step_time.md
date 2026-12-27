# GRPO T4 smoke: step time per backend

Smoke: HuggingFaceTB/SmolLM2-135M 3-shot on a fixed uncalibrated task mix, 10 steps at lr 1e-05; timing and memory only, not an RL result.

| backend | ok | steps | generate s | train s | sync s | step s | gen tok/s | peak alloc GB | peak used GB | eval s | projected 300-step h |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| hf | yes | 10 | 125.5 | 46.4 | 0.00 | 171.9 | 987 | 10.18 | 10.97 | 143.4, 142.7 | 18.46 |
| vllm | yes | 10 | 30.3 | 25.2 | 0.04 | 55.5 | 4123 | 7.97 | 14.45 | 40.7, 42.5 | 5.83 |

Seconds are means over steps 2..N (step 1 is warm-up). Projection = steady step time x 300 + 13 evals scaled to 512 problems; it is an estimate, not a measurement.
