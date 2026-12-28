## 1. Question and design

### 1.1 Question (two-sided)

Recent papers find that the LR cooldown at the end of pretraining lowers loss, but leaves a sharper model that does **worse after SFT**:
- Yano et al. 2026, arXiv:2603.16127;
- Aleph Alpha 2026, arXiv:2609.08966 (Constant and Merge beat Cooldown after SFT; Cooldown fails by repetition and not stopping; "solution density" 27% / 13% / 0%);
- Watts, Li et al. 2026, arXiv:2605.02105;
- arXiv:2604.13627.

None tests RL. Phase 1 asks whether the RL-trainability (GRPO with verifiable rewards) of a base checkpoint depends on whether it was cooled down, and in which direction. "Cooldown hurts RL as it hurts SFT" and "RL is indifferent to the cooldown, or repairs it" are both results.

Phase 1 is a pilot: ≤ 135M parameters, mostly free GPUs. Its job is to see whether an effect is visible, and in which direction, with enough rigour to decide whether to spend money at 360M–1.7B. The full spec is [EXPERIMENT_SPEC.md](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/EXPERIMENT_SPEC.md).

### 1.2 Models and data

| | Track N ("nano", from scratch; seeds and dose–response) | Track S (SmolLM2-135M; credibility track) |
| --- | --- | --- |
| Model | Llama-style: 10 layers, d = 640, 10 heads, SwiGLU 1,728, RoPE, RMSNorm, tied embeddings. **49.6M non-embedding, 81.0M total** parameters. SmolLM2 tokenizer (49,152), context 1,024 | SmolLM2-135M. Starting point: the official nanotron `135M/pre-decay` checkpoint (step 1.6M, LR still at its 3e-3 peak), converted with its AdamW state. Checked: pre-decay 2.474 vs released final 2.355 on 524k val tokens |
| Stable phase | 0.8B tokens at constant **peak LR 2e-3** (pre-registered sweep {1e-3, 2e-3, 4e-3}; 4e-3 failed the loss clause), 8M-token warmup. Batch 131,072 tokens. AdamW (0.9, 0.95), wd 0.1, clip 1.0, fp16 + GradScaler, fused AdamW + torch.compile | A_S = a 200-step (52.4M-token) re-warm to 3e-3 from the pre-decay checkpoint. Batch 262,144 tokens, wd 0.01 |
| Branch budget T | 0.2B tokens (0.8B → 1.0B) | 0.5B tokens (52.4M → 552.6M) |
| Seeds | 3 (init + data order) | 1 (data order) |
| Data | 1.225B tokens: FineWeb-Edu sample-10BT (1.11B) + synthetic verifiable tasks (90M, 7.5% of the 1.2B training tokens) | 620M tokens: smollm-corpus FineWeb-Edu-dedup 360M, Cosmopedia-v2 120M, FineMath-4+ 75M, synthetic tasks 45M |
| Validation | val_mix 19,979,190 tokens + val_fwe 4,994,286 (pure FineWeb-Edu) | val_mix 20M tokens |
| Answer marker | `####` | `Final answer:` (FineMath uses `####` as a heading in 16% of its documents; human decision D4) |
| Pretraining hardware | 1 × RTX 4090 (Runpod) | RTX 4090 (re-warm, B_S, C_S attempt 1); Azure Spot A100 80 GB (C_S attempt 2) |

Synthetic tasks: multi-digit add, sub and mul with a fixed scratchpad, sorting, max, min and count. The train / val / test split is a hash of the question text, and **0 test questions are in training** (checked on 988k + 494k questions).

### 1.3 Arms (they differ only in the LR schedule, or the merge op; audited by `configs/audit_track_n.py`)

| Arm | Definition | Track N | Track S |
| --- | --- | --- | --- |
| **A** (WSO, "skip the cooldown") | the stable checkpoint itself | 0.8B tokens | A_S, 52.4M |
| **B** (cooldown) | +T tokens, LR decays linearly to 0 | 1.0B | B_S, 552.6M |
| **B′** (`Bp`) | +T, 1-sqrt decay to 0 | 1.0B | — |
| **F** | +T, linear decay to 0.1× | 1.0B | — |
| **C** (constant; compute-matched control for B) | +T at the peak LR | 1.0B | C_S: unstable 2 of 2 attempts |
| **D** (merge) | uniform average of C's 20 snapshots (every 5% of T) | from 1.0B of C | D_S: not built (exploratory Dx instead) |
| **E05, E10, E25, E50** (dose) | constant, then linear decay over the last 5 / 10 / 25 / 50% of T | 1.0B | — |

### 1.4 RL recipe (identical for every arm)

- **Algorithm:** Dr.-GRPO-style length-unbiased loss. Group 8, 64 prompts per step, 256 max new tokens, T = 1.0, clip 0.2, **KL 0** (KL = 1e-3 as a robustness run on A and B only), constant RL LR, **300 steps**.
- **Software:** generation with vLLM 0.35.0 in fp16, fp16 autocast training (`rl/grpo.py`, `rl/generation.py`).
- **Reward:** 1.0 for an exact answer after the marker, 0.1 for producing the field (`tasks/verify.py`).
- **Eval:** every 25 steps, plus step 0, on 512 held-out problems. Metrics: pass@1 greedy, and pass@1 and pass@8 at T = 1 (8 samples per problem). **Primary metric:** pass@1 at T = 1 at step 300, and Δ = pass@1(300) − pass@1(0).
- **Tasks**, frozen by calibrating arm A to pass@1 ≈ 0.10–0.40 and pass@32 ≈ 0.60–0.90:
  - Track N: **3-digit multiplication + 8-item sorting** (`configs/stage4/task_config_track_n.json`).
  - X1: mul 5 + sort 10.
  - Track S: add 3 + sub 2 + sort 7.
- **RL-LR sweep (pre-registered):** {3e-6, 1e-5, 3e-5} on A and B, all seeds. The best LR is the highest seed-mean pass@1 at step 300. **Picks: A 3e-5, B 1e-5.** Every other arm runs at both picks, so neither arm is favoured.
- **Counting rule:** a run counts if it reaches step 300 with ≤ 1% (3) skipped steps. **All 89 runs count; 0 duplicates.**
- **RL hardware:** every Track N run on a T4 (Kaggle, Colab or Azure Spot); every Track S run on the A100's GRPO slots.

### 1.5 Pre-registered hypotheses and decision rule (spec § 7, verbatim in substance)

**Primary outcome:** Δ = pass@1(after RL) − pass@1(before RL), and final pass@1 after RL, per arm, as mean ± sd over seeds.

| | Hypothesis | Status |
| --- | --- | --- |
| H1 | SFT replication: after SFT, B < A and B < C in pass@1, and/or B forgets more | **not run** (Stage 5) |
| H2 | **Main:** after RL, is final pass@1(B) < pass@1(A, C or D)? Either answer is a result; 95% CI from seeds | **answered: no** (§ 6) |
| H3 | Δ correlates with starting flatness (trace, density, entropy) across arms × seeds × E | correlations present, confounded by headroom (§ 6) |
| H4 | If B shows the Aleph-Alpha failure (long, repetitive, non-stopping outputs), does RL fix it? | **no such failure exists here** (§ 6A) |
| H5 | D matches B's val loss within 20% of the B–C gap **and** matches A/C's RL outcome | loss part yes; RL part: D matches **B**, not A/C (§ 6) |
| H6 | A monotone trend of final pass@1 after RL vs cooldown length (E) | **yes, increasing** at 1e-5; rising but not monotone at 3e-5 (§ 6) |

**Decision rule at the end of Phase 1:**
- **GO** (spend on 360M/1.7B): H2 shows a gap ≥ 2 seed-std in either direction in Track N, **and** the same sign in Track S, **and** G1 passed.
- **CONDITIONAL:** a gap in one track only, or H1 failed to replicate. Report, propose the cheapest fix, and stop.
- **NO-GO:** no gap, flat mechanism correlations, G1 passed. Write it up as "RL is schedule-invariant at small scale".
