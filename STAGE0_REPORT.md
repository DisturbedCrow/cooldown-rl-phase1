# Stage 0 report

Status: **done** for every check that a probe can answer. Maximum session runtime and the concurrent-kernel limit are measured in Stage 1–2 runs, not with a dedicated probe (a 12 h probe would spend 12 GPU-hours to learn one number).

| Check | Result | Evidence |
| --- | --- | --- |
| Accelerator attached | Both accounts: 2 × Tesla T4, 15,360 MiB each; PyTorch sees 2 GPUs. | `smoke-a`, `smoke-b`, every later kernel's `nvidia-smi` |
| Nano (49.6M non-embedding, 81.0M total) fp16 tokens/s, one T4 | 16,429 (profile-a) and 15,741 (profile-a2) at micro-batch 8 × 1024, no checkpointing; 15.2k–16.4k inside the real training loop (resume-a1/a2) | `profile-a`, `profile-a2`, `resume-a*` `train_log.csv` |
| SmolLM2-135M fp16 tokens/s, one T4 | 7,250 (profile-a) and 7,415 (profile-a2) at micro-batch 4 × 1024 | same |
| Peak memory | 9.17 GB nano, 8.59 GB 135M (benchmark); 9.83 GB nano in the training loop | same |
| Quota | 30.00 GPU h + 20.00 TPU h per account per week. On 2026-12-26 both accounts show 0.00 h used; next refresh 2027-01-02 00:00 UTC. | `kaggle quota` |
| Concurrency per account | At least 1 GPU kernel; the higher limit is still to be measured (planned: two queued GPU kernels in Stage 2). | pending |
| Maximum observed runtime | Longest so far 6 min (vllm-a2). Measured on the first long Stage 2 segment. | pending |
| 2-segment `kernel_sources` chain (toy) | Passed: the child read the parent's `stage0.json`. | `chain-a2` |
| 2-segment chain with a real checkpoint | **Passed**: `resume-a2` found `resume-a1`'s `ckpt.pt` (step 30) in `/kaggle/input`, resumed at step 30 and finished at step 60, 0 non-finite steps, log continued in one CSV. A CPU test also checks that two segments give the same weights as one uninterrupted run. | `resume-a1`, `resume-a2`, `tests/test_pretrain.py` |
| vLLM on T4 | **Works**: vLLM 0.35.0 (pulls PyTorch 2.14.0+cu130) loaded SmolLM2-135M in fp16 in 73 s and generated 3,670 tokens for 64 prompts in 2.98 s (1,231 tokens/s, eager mode, one T4). Install takes 241 s. | `vllm-a2` `vllm.json` |

## What failed and why

- `gvivek008/...-vllm-b` and `vivekgupta008/...-vllm-a` failed with `ImportError: cannot import name '_chunk_or_narrow_cat'`. The kernel imported the image's PyTorch, then `pip install vllm` replaced PyTorch on disk, and vLLM loaded against the mixed versions. `kaggle_harness/vllm_probe.py` now installs and imports in a fresh process; that run (`vllm-a2`) passed.
- The first smoke run cloned the repository under `/kaggle/working`, so source files leaked into outputs. Clones now go to `/kaggle/temp`.

## Provenance note

`vllm-a2`, `profile-a2`, `resume-a1` and `resume-a2` were run on 2026-12-21 by a second agent session from notebooks that applied a patch (sha256 `fecd5455…`) on top of commit `e1ff337`. That patch is now merged unchanged as commit `dfae509`, so those results map to code in the repository.

## Consequence for the plan: measured speed vs the brief's budget

Measured speeds are about 0.65× (nano) and 0.6× (135M) the brief's targets. Single-T4 hours at measured speed, before evaluation and data-loading overhead:

| Block | Brief | At measured speed |
| --- | --- | --- |
| Track N LR sweep, 3 × 100M | 1.5 | 5.2 |
| Track N stable, 3 × 0.8B | 10.5 | 41.7 |
| Track N arms B, B′, C, F, E×4 (E 100% = B), 3 seeds × 0.2B | 27 | 83 |
| Track S branches B, C, 0.5B each | 12 | 38 |
| Pretraining subtotal | 51 | **168** |

Because two arms share one session (one per T4) and quota counts session time, 168 single-T4 hours are about 84 session hours, about 1.4 account-weeks. Two accounts give 60 session hours a week, so pretraining alone takes about 1.5 calendar weeks. GRPO time is not yet measured. **Decision:** keep the full pre-registered matrix and apply the §9 cut order (E to 3 lengths, then B′, then F) only if the projected end date passes four calendar weeks after Stage 3 starts. A throughput profile with fused AdamW and `torch.compile` runs before Stage 2; any speedup applies to every arm identically.

## What would change my mind

A 12 h Stage 2 segment that is killed before `max_minutes` would mean the 660-minute segment length is wrong and every chain must be cut shorter.
