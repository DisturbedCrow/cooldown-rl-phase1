# Does skipping the LR cooldown make base models easier to improve with RL? — Phase 1 updates

*Last updated: 2026-12-26 (IST). Code: [github.com/DisturbedCrow/cooldown-rl-phase1](https://github.com/DisturbedCrow/cooldown-rl-phase1). Every number below links to a committed log or a script that regenerates it.*

## Summary

Recent papers show that the learning-rate cooldown at the end of pretraining lowers loss but leaves a sharper model that does **worse after supervised fine-tuning**. Nobody has tested whether the same holds for **reinforcement learning** (GRPO with verifiable rewards). Phase 1 is a small, free-GPU pilot (a 50M-parameter model trained from scratch, plus SmolLM2-135M) that asks one question in both directions: is a model that skipped its cooldown easier or harder to improve with RL? The arms differ only in their LR schedule; the hypotheses and decision rules were fixed before any RL result.

**Where we are:** Stage 0 (infrastructure) is finished and Stage 1 (data) is running. Two free Kaggle accounts (30 GPU-hours per week each, 2 × T4 per session) work, checkpoints carry over between 12-hour sessions, and vLLM generation works on T4. Data builds started on 2026-12-26 and should finish within hours. The main finding so far is a planning one: measured T4 throughput is about 0.6× the brief's assumption, so pretraining needs about **168 single-GPU hours rather than 51**. That is roughly 1.5 calendar weeks of pretraining on two accounts before RL starts. No experimental result exists yet.

---

## Phase status at a glance

| Stage | What it is | Status |
| --- | --- | --- |
| 0. Harness and verification | Kaggle job pushing, polling, resume chains, throughput, vLLM | **Done** (2 small items measured during Stage 2) |
| 1. Data | Tokenized web/edu corpus + synthetic verifiable tasks, train/val/test splits | **Running** (smoke runs green; full builds on Kaggle CPU) |
| 2. Stable phase | Track N: 3 seeds × 0.8B tokens at constant LR; Track S: SmolLM2-135M pre-decay checkpoint | Code ready and tested; waits for Stage 1 data |
| 3. Arms + G1 gate | Cooldown / constant / merge / cooldown-length arms, sharpness and solution-density measurements | Branching code ready and tested |
| 4. RL (GRPO) | Same recipe on every arm, pre-registered RL-LR sweep | Not started |
| 5. SFT arms, SFT→RL | Replicate the published SFT finding at our scale | Not started |
| 6. Write-up | RESULTS.md, paper skeleton, GO / CONDITIONAL / NO-GO | Not started |

---

## Phase 0 — Harness and verification (done)

### What was built

- `kaggle_harness/push_job.py`: renders a private Kaggle kernel that clones the repository at an exact commit and runs one stage. It refuses to run from uncommitted code, so every kernel maps to a commit.
- `kaggle_harness/poll.py`: waits for a kernel and downloads only its small outputs (logs, JSON, CSV); multi-GB data and checkpoints stay on Kaggle.
- `train/pretrain.py`: resumable fp16 training loop. Everything that decides the next update (weights, optimizer, loss scaler, step, tokens seen) is in the checkpoint, and the data for step *k* depends only on (seed, *k*), so a resumed run sees the same stream.
- `kaggle_harness/vllm_probe.py`: installs vLLM in a fresh process, which the first attempt lacked (see "What failed").

### Measurements

| Check | Result |
| --- | --- |
| Hardware | Both accounts: 2 × Tesla T4, 15,360 MiB each |
| Quota | 30 GPU-h + 20 TPU-h per account per week; both at 0 h used on 2026-12-26, refresh 2027-01-02 |
| Concurrent kernels | At least 2 per account (a data build and a test kernel ran together) |
| Nano throughput | 16,085 tokens/s (0.64× the 25k target) |
| SmolLM2-135M throughput | 7,332 tokens/s (0.61× the 12k target) |
| Peak memory | 9.2 GB (nano), 8.6 GB (135M) of 15 GB |
| Resume across kernels | Passed with a real checkpoint (figure below) |
| vLLM 0.35.0 on T4 | Works: 64 prompts, 3,670 tokens in 2.98 s (1,231 tok/s, one T4); 241 s install, 73 s model load |

![Training throughput](https://raw.githubusercontent.com/DisturbedCrow/cooldown-rl-phase1/master/analysis/fig/stage0_throughput.png)

![Resume chain](https://raw.githubusercontent.com/DisturbedCrow/cooldown-rl-phase1/master/analysis/fig/stage0_resume_chain.png)

### What failed, and the fix

- The first two vLLM probes failed (`ImportError: _chunk_or_narrow_cat`). The kernel had already imported PyTorch when `pip install vllm` replaced PyTorch on disk. The probe now runs in a fresh process, and it passed.
- The first smoke kernel cloned code into the output folder, so source files leaked into outputs. Clones now go to `/kaggle/temp`.
- The first Stage 1 smoke failed because the job template called `nvidia-smi` on a CPU machine. Fixed, and the rendered template is now executed end to end in a local test.

### What it means for the plan

At measured speed, pretraining costs about 3.3× what the brief estimated:

![Budget](https://raw.githubusercontent.com/DisturbedCrow/cooldown-rl-phase1/master/analysis/fig/stage0_budget.png)

Two arms share each session (one per T4) and quota counts session time, so the 168 single-GPU hours are about 84 session-hours. With two accounts (60 session-hours a week), pretraining alone takes about 1.5 calendar weeks. **Decision:** keep the full pre-registered matrix. Apply the brief's cut order (cooldown-length arm E down to 3 lengths, then the 1-sqrt cooldown B′, then the min-LR arm F) only if the projected end date passes four weeks after Stage 3 starts. A profile of fused AdamW and `torch.compile` is queued; any speedup applies to every arm identically.

---

## Phase 1 — Data (running)

### Design

- **Track N mix** (1.2B training tokens): 92.5% FineWeb-Edu (`sample-10BT`) + 7.5% synthetic verifiable tasks.
- **Track S mix** (0.6B training tokens), a proxy for SmolLM2's own mix: 60% smollm-corpus FineWeb-Edu-dedup, 20% Cosmopedia-v2, 12.5% FineMath-4+, 7.5% synthetic tasks.
- **Validation**: 20M held-out tokens of each track's mix and 5M tokens of pure FineWeb-Edu. A document is held out when a hash of its text lands in 4 of 100 buckets, so train and validation never share a document.
- **Synthetic tasks**: multi-digit addition, subtraction and multiplication, list sorting, max/min and counting, each with a fixed scratchpad and a final `#### <answer>` line. A hash of the question text fixes its split (train 93%, val 2%, test 5%), so a test question can never appear in training at any difficulty or seed. The build checks this for every training question.
- Every source is pinned to a Hugging Face revision; the SmolLM2 tokenizer is pinned to a model revision.

Example training items:

```
Q: 5854 * 68
A: 5854*8=46832; 5854*60=351240; 0+46832=46832; 46832+351240=398072
#### 398072

Q: sort 50 77 77 59 1
A: take 1 -> 1; take 50 -> 1 50; take 59 -> 1 50 59; take 77 -> 1 50 59 77; take 77 -> 1 50 59 77 77
#### 1 50 59 77 77
```

### Smoke results (1/1000 scale)

Both smoke builds produced exact token quotas per source, 0 leaked training questions, and identical output on repeat runs (CPU test). Characters per token: 4.5 for web/edu text, 3.2 for FineMath, 1.3 for synthetic tasks (the tokenizer splits digits).

### Running now

| Kernel | Account | Purpose |
| --- | --- | --- |
| `cooldown-phase1-s1-data-n` | vivekgupta008 | Track N data for the seeds on this account |
| `cooldown-phase1-s1-data-n` | gvivek008 | Same build on the second account (private outputs cannot cross accounts); shard hashes must match |
| `cooldown-phase1-s1-data-s` | gvivek008 | Track S data |
| `cooldown-phase1-s0-profile-opts` | vivekgupta008 | Fused AdamW / `torch.compile` throughput and two-arm contention (queued for a GPU) |

---

## Phase 2 onward — what is ready

- **Branching** (`init_from`): an arm starts from the stable checkpoint with its weights, optimizer state, step and data position, and changes only the LR schedule. Any other config difference is refused (tested).
- **Arm schedules** from one function: constant (A/C), linear to zero (B), 1-sqrt (B′), late-start cooldowns (E), decay to 0.1× (F) (tested).
- **Snapshots** for the merge arm D: fp16 weights at fixed token marks during arm C (tested).
- **Validation loss** every N tokens on both validation sets, with the same batches for every arm (tested).
- **Two arms per session** (`train/run_pair.py`): one process per T4; finds data and parent checkpoints by name in the kernel inputs (tested).

All 12 CPU tests pass on Kaggle at commit `c60f941`.

---

## Open questions for reviewers

Please comment on any of these; answers will be applied and noted here.

1. **Choosing the Track N peak LR.** The brief says "pick the largest stable one" of {1e-3, 2e-3, 4e-3} on 100M tokens. Proposed rule, to be fixed before the sweep runs: the largest LR with no non-finite steps, no loss spike (training loss above 1.5× its running minimum after warmup), and final validation loss within 2% of the best of the three. Is 2% the right tolerance?
2. **Cooldown branch length.** T = 0.2B tokens is 25% of the stable phase for Track N, and 0.5B for Track S. The G1 gate (cooldown must lower val loss by ≥ 3× the seed std) protects against a too-short cooldown. Any reason to expect 25% to be too long for the "sharpness" effect to appear?
3. **Calendar vs scope.** The full matrix takes about 3–4 calendar weeks on two accounts (GRPO time is not measured yet). Should we apply the pre-registered cuts now to reach an RL signal sooner, or keep the full matrix as planned?
4. **Optimizer state for Track S.** The SmolLM2 pre-decay checkpoint comes with optimizer state; the brief allows a fresh AdamW state in Phase 1. Should we keep the original state when conversion allows it?

## Log of updates

- **2026-12-26** — Stage 0 closed (vLLM and the real resume chain verified); Stage 1 code merged and tested; full data builds launched on both accounts; figures added.
- **2026-12-21/22** — Harness built; T4 hardware, quota, throughput and the toy chain measured.
