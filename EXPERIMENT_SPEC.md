# CODEX TASK: Phase 1 of "Does skipping the LR cooldown make base models easier to improve with RL?"

You are an autonomous research engineer. You will run the entire Phase 1 pilot of this project end-to-end:
write the code, validate it on CPU, launch GPU jobs on Kaggle (free T4 GPUs), babysit them, pull results,
analyse them after every stage, decide go/no-go against the pre-registered criteria below, and produce a
write-up with figures. Work until Phase 1 is complete or a STOP gate fires. Keep a running `STATUS.md`
(updated at least daily) so the human can catch up in two minutes.

Everything below is the spec. Where I say "verify", do not trust my number — check it in Stage 0.

---

## 0. The research question and why it matters

Pretraining normally ends with a learning-rate cooldown (WSD / cosine decay to ~0). Recent papers show the
cooldown improves pretraining loss but produces **sharper** checkpoints that are **worse after SFT**:

- Yano et al. 2026, *Pre-training LLM without LR Decay Enhances SFT*, arXiv:2603.16127 — "WSO" (warmup-stable-only, no decay) beats decay schedules after SFT at 1B/8B, with flatter minima. SFT only.
- Aleph Alpha 2026, *Good Pretraining, Bad SFT*, arXiv:2609.08966 — 30B-A3B MoE; Constant and Merge (checkpoint average) beat Cooldown after the full SFT pipeline (0.360/0.363 vs 0.247); Cooldown's failure is largely repetition / failure to stop; sweeping SFT LR does not close the gap; "solution density" (fraction of random weight perturbations that keep task performance) is 27% / 13% / 0% for Constant / Merge / Cooldown. **RL explicitly excluded; authors say RL "could repair Cooldown's repetition and reverse the rankings again."**
- Watts, Li et al. (CMU) 2026, *Sharpness-Aware Pretraining Mitigates Catastrophic Forgetting*, arXiv:2605.02105 — shorter annealing (5% vs 20%) improves the learning–forgetting tradeoff after SFT; RL named as open.
- *(How) Learning Rates Regulate Catastrophic Overtraining*, arXiv:2604.13627 — LR decay increases sharpness of the pretrained model, which worsens forgetting during SFT.

**Nobody has tested RL (GRPO / RLVR).** Our question: *Is the RL-trainability of a base checkpoint affected
by whether it was cooled down, and in which direction?* Both answers are publishable:
(a) cooldown hurts RL as it hurts SFT; (b) RL repairs or is indifferent to cooldown, reversing the SFT story.
Phase 1 is a small-scale pilot (≤135M params, free GPUs) whose only job is to find out whether the effect is
visible and in which direction, with enough rigour that we can decide whether to spend money on 360M–1.7B.

Keep this two-sided framing. Do not try to make one answer come out.

---

## 1. Hard rules

1. **No LoRA / adapters.** The question is about full-weight plasticity. Full fine-tuning only.
2. **Arms differ only in the LR schedule (and the merge op).** Same data stream, same data order (seeded), same token budget, same batch size, same optimizer hyperparameters, same code SHA. Any other difference invalidates the arm.
3. **No per-arm tuning** except the pre-registered sweeps in §6. The same post-training recipe is applied to every arm.
4. **Seeds.** Report mean ± std over seeds. Never report a single seed as a result. Never drop a seed.
5. **Pre-registration.** The hypotheses and decision rules in §7 are fixed before you see RL results. If you change an analysis after seeing results, label it "post-hoc" in the write-up.
6. **Reproducibility.** Every job runs a pinned git SHA. Every run saves its full config JSON next to its outputs. Every figure has a script that regenerates it from logged CSV/JSON.
7. **Kaggle accounts.** Use only the credentials the human puts in `accounts.yaml`. Never create accounts. Kaggle bans duplicate accounts and bans propagate; if an account is flagged, stop using it and tell the human.
8. **Money.** You have zero budget. Never trigger paid services. If something needs money, write it in `STATUS.md` under "Needs human decision" and continue with what is free.
9. **Ask before destroying.** Never delete Kaggle datasets/kernels or local checkpoints without listing them in `STATUS.md` first.
10. **Honesty in reporting.** If a run failed, say it failed. If a number is from a reduced setting, say so. No silent substitutions.

---

## 2. Compute reality (design everything around this)

Kaggle free tier per account (verify all of this in Stage 0 with a test kernel and the account's quota page):
- GPU sessions: 2× NVIDIA T4 (16 GB each) or 1× P100 depending on accelerator setting. We want **2× T4**.
- Quota: ~30 GPU-hours per week per account, resets weekly. Quota counts session wall-clock, not GPU count — so **run two arms in one session, one process per T4** (`CUDA_VISIBLE_DEVICES=0` / `=1`). This doubles throughput per quota-hour.
- Max session length ~12 h for a background ("Save & Run All" / API push) run. Design every job to **checkpoint every 15–20 minutes** and to be **resumable** from its own previous output.
- Internet must be enabled in the kernel (needs a phone-verified account) to `pip install` and pull data/models.
- T4 = Turing: **no bf16**, no FlashAttention-2. Use `torch.autocast(dtype=torch.float16)` + `GradScaler`, fp32 master weights, PyTorch SDPA (memory-efficient kernel). Watch for fp16 overflow in the LM head / attention logits.
- Realistic throughput on one T4: ~15–25 TFLOPS effective. Targets: ≥25k tokens/s for the 50M model, ≥12k tokens/s for SmolLM2-135M. If you're under half of these, profile before launching long runs.

Multiple accounts: a job scheduler assigns jobs to whichever account has the most remaining quota this week.
Track quota yourself (sum of session durations per account per week) because the API may not expose it.

Local machine (where you run): assume **no GPU**. It is for code, CPU unit tests with tiny models, pushing/polling
Kaggle jobs, downloading logs, analysis and plots.

Rough Phase 1 budget (GPU-hours, single-T4-equivalent): see §9. Expect ~80–100 GPU-h ⇒ 2–3 account-weeks,
or 1 week with 3 accounts. Plan the queue so nothing idles.

---

## 3. Kaggle execution harness (build this first — Stage 0)

Build `kaggle_harness/` with:

- `accounts.yaml` (human-provided): list of `{name, username, key, phone_verified: true}`. Load into env `KAGGLE_USERNAME/KAGGLE_KEY` per job. Never commit this file (add to `.gitignore`).
- `push_job.py`: given a job spec (arm, seed, stage, resume_from), writes a kernel directory with `kernel-metadata.json` (`id`, `title`, `code_file`, `language: python`, `kernel_type: script`, `is_private: true`, `enable_gpu: true`, `enable_internet: true`, `dataset_sources: [...]`, `kernel_sources: [...]`) and runs `kaggle kernels push -p <dir>`. The script `run.py` in the kernel must: `pip install` pinned deps, `git clone` our repo at a pinned SHA, download inputs from the attached datasets/kernel outputs, run the stage for at most `--max_minutes` (default 660 to stay under 12 h), save checkpoints + logs to `/kaggle/working`, and exit 0.
- `poll.py`: `kaggle kernels status <id>` loop with backoff; on `complete`, `kaggle kernels output <id> -p runs/<id>/`; on `error`, pull the log and classify (OOM / quota / network / bug). Retry network/quota errors on another account; never auto-retry a bug more than once without a code change.
- `chain.py`: resume chains — segment k+1 lists segment k's kernel as a `kernel_sources` input and resumes from its latest checkpoint. Keep segment outputs small (delete all but the latest full checkpoint, keep every eval JSON and the training CSV).
- `scheduler.py`: job queue in `queue.yaml` with dependencies (branch jobs depend on the stable checkpoint; RL jobs depend on branches). Dispatch to accounts by remaining quota; at most N concurrent kernels per account (verify the concurrency limit in Stage 0; assume 1–2).
- Code delivery to kernels: `pip install git+https://github.com/<REPO>@<SHA>`. Data delivery: Kaggle **datasets** (tokenized shards, ≤ a few GB each; private). Model delivery: HF Hub (public models) or Kaggle datasets for our own checkpoints.
- A `--smoke` flag on every stage that runs ≤3 minutes on tiny settings. Every kernel is first pushed in smoke mode; only after a green smoke run do you launch the real job.
- Logging: per-step CSV (`step, tokens, lr, loss, grad_norm, tok_per_s, mem_gb`) + periodic eval JSON. Optional W&B only if the human provides a key; never block on it.

Stage 0 deliverable: `STAGE0_REPORT.md` with: accelerator actually attached (from `nvidia-smi`), measured
tokens/s for the 50M and 135M configs in fp16, peak memory, quota per account, max runtime observed, whether
`kernel_sources` chaining works (prove it with a 2-segment toy chain), and vLLM-on-T4 status (§6).

---

## 4. Models and data

### 4.1 Two model tracks (both run in Phase 1)

**Track N ("nano", from scratch — primary for seeds and the cooldown-length sweep).**
- Llama-style decoder, ~50M non-embedding params (e.g. 8 layers, d=512, 8 heads, SwiGLU, RoPE, RMSNorm, tied embeddings), SmolLM2 tokenizer (vocab 49,152), context 1024.
- Stable phase: 0.8B tokens at constant LR (after 1% warmup). Peak LR: sweep {1e-3, 2e-3, 4e-3} on 100M tokens first, pick the largest stable one (the question is about large-LR stable phases; a too-small LR washes out the effect). AdamW β=(0.9,0.95), wd 0.1, grad clip 1.0, batch 128k tokens (grad-accumulate on T4).
- 3 seeds (seed affects init and data order). Each seed yields one stable checkpoint S.

**Track S (SmolLM2-135M, real pretrained model — the credibility track).**
- Obtain a **stable-phase** checkpoint. Preferred: `HuggingFaceTB/SmolLM2-nanotron-ckpt` → `135M/pre-decay` (has optimizer state) converted to HF with nanotron's conversion script. Fallback: the latest revision of `HuggingFaceTB/SmolLM2-135M-intermediate-checkpoints` that precedes the decay phase (read arXiv:2502.02737 and the model card to find the decay start; confirm the chosen checkpoint's val loss is clearly above the final `HuggingFaceTB/SmolLM2-135M`).
- Fresh AdamW state is acceptable in Phase 1 (document it). Re-warm LR over 200 steps to the stable LR, then branch. Batch 128k–256k tokens, context 1024 (their batch was ~1M tokens; document the difference as a limitation).
- 1 seed in Phase 1 (seed = data order); 2 if quota allows.

### 4.2 Data (identical stream for all arms within a track)

- Web/edu: `HuggingFaceFW/fineweb-edu` (`sample-10BT`) and, for Track S, the SmolLM2 mixture proxies `HuggingFaceTB/smollm-corpus` (fineweb-edu-dedup, cosmopedia-v2) + `HuggingFaceTB/finemath`.
- **Synthetic verifiable-task corpus (5–10% of the mix)** so tiny models have nonzero pass@k on the RL tasks: generate with `tasks/gen.py` — multi-digit addition/subtraction/multiplication with a fixed scratchpad format, short-list sorting, max/min, counting; each example ends with `#### <answer>`. Hold out a disjoint test split by seed; make sure no test problem appears in training (hash check).
- Pre-tokenize into uint16 memmap shards on a Kaggle **CPU** kernel, upload as a private Kaggle dataset per tokenizer. Record exact dataset versions in configs.
- Validation: 20M held-out tokens of the same mix + 5M tokens of pure FineWeb-Edu (report both).

---

## 5. Arms (the experiment matrix)

From each stable checkpoint S (per track, per seed), with branch budget T tokens
(Track N: T = 0.2B; Track S: T = 0.5B), produce:

| Arm | Definition | Purpose |
|---|---|---|
| **A** WSO | S itself, no further training | the "skip the cooldown" checkpoint |
| **B** Cooldown | S + T tokens, LR decays linearly to 0 (also run 1-sqrt decay as B′ in Track N) | the standard release checkpoint |
| **C** Constant | S + T tokens at the stable LR | compute-matched control for B |
| **D** Merge | uniform/EMA average of the last 10–20 checkpoints of C (WSM-style, no training) | free decay substitute |
| **E** Cooldown length | Track N only: cooldown over the last {5%, 10%, 25%, 50%, 100%} of T, rest constant | dose–response |
| **F** Min-LR | Track N only: B but decaying to 0.1× instead of 0 | does "how far down" matter |

Save checkpoints at the end of each arm, plus every 5% of T for C (needed for D).

**Gate G1 (must pass before any RL):** B's validation loss must be clearly below C's and A's
(≥ 3× the seed-to-seed std of C's val loss in Track N; a visible drop in Track S). If the mini-cooldown doesn't
lower loss, it's not a cooldown, and the rest of Phase 1 is meaningless. If G1 fails: double T once; if it still
fails, STOP and report.

---

## 6. Post-training on every arm

### 6.1 RL task family and calibration
- Tasks from `tasks/` (§4.2). **Calibrate difficulty before RL:** for arm A, sweep digit counts / list lengths so that base pass@1 ≈ 10–40% and pass@32 ≈ 60–90% at temperature 1.0. Freeze that task config for the whole phase. Report pass@k (unbiased estimator, k ∈ {1,2,4,8,16,32,64}) for every arm before RL.
- Verifier: exact match on the `#### <answer>` field (strip whitespace). Format reward 0.1 for producing the field at all.

### 6.2 GRPO recipe (identical across arms)
- Prefer TRL `GRPOTrainer` with vLLM (`vllm_mode="colocate"`, fp16). If vLLM won't run on T4 in Stage 0, fall back to a minimal self-written GRPO loop with batched HF `generate` (document which one you used; use the same one for all arms).
- Group size 8, 64 prompts/step, max new tokens 256, temperature 1.0, clip 0.2, KL coefficient 0 (Dr.-GRPO-style length-unbiased loss; add KL=1e-3 as a robustness run on arms A and B only), 300 steps, eval every 25 steps on 512 held-out problems: pass@1 greedy, pass@1 and pass@8 at T=1.0.
- **RL learning-rate sweep (pre-registered):** {3e-6, 1e-5, 3e-5} on arms A and B, all seeds; the other arms use the best LR for A *and* the best LR for B (so neither is favoured). This is the RL analogue of Aleph Alpha's SFT-LR sweep — without it, reviewers will say "cooldown just needs a bigger LR".
- Log per step: mean reward, reward std, **token entropy** of rollouts, KL(π_t‖π_0), response length, repetition rate (fraction of rollouts with a 4-gram repeated ≥3×), fraction hitting max length, grad norm, update norm ‖θ_t − θ_0‖.

### 6.3 SFT replication arm
- SFT each of A/B/C/D on 20k synthetic solved examples (1 epoch, LR sweep {1e-5, 3e-5, 1e-4}), evaluate pass@1 and the pretraining val loss (forgetting). This replicates the published SFT finding at our scale; if it does **not** replicate (B not worse than A/C after SFT), say so loudly — it changes how to read the RL result.
- Then SFT→GRPO on A and B (best SFT LR) to test the standard pipeline.

### 6.4 Optional (only if quota remains): "RL-then-anneal"
- Take A after RL, then run a short cooldown (0.25 T) on the pretraining mix + 10% RL prompts. Does it recover B's val loss without losing the RL gain? This is the constructive recipe for the paper.

---

## 7. Pre-registered hypotheses and decision rules

Primary outcome: **Δ = pass@1(after RL) − pass@1(before RL)** and **final pass@1 after RL**, per arm, mean ± std over seeds.

- **H1 (SFT replication):** after SFT, B < A and B < C in pass@1 and/or B forgets more (higher val loss). Expected direction from the literature.
- **H2 (main):** after RL, is final pass@1(B) < pass@1(A or C or D)? Either answer is a result. Report with 95% CI from seeds.
- **H3 (mechanism):** Δ correlates with starting flatness (lower Hessian trace / higher solution density / higher starting entropy) across arms × seeds × cooldown lengths (E). Report Spearman ρ and a scatter.
- **H4 (repair):** if B shows the Aleph-Alpha failure (long, repetitive, non-stopping outputs), does RL fix it (repetition rate, max-length rate before vs after)?
- **H5 (merge):** D matches B's val loss within 20% of the B–C gap *and* matches A/C's RL outcome.
- **H6 (dose–response):** monotone trend of final pass@1 after RL vs cooldown length in E.

Decision at the end of Phase 1:
- **GO** (recommend spending on 360M/1.7B): H2 shows a gap ≥ 2 seed-std in either direction in Track N *and* the same sign in Track S, and G1 passed.
- **CONDITIONAL**: gap in one track only, or H1 failed to replicate → report, propose the cheapest fix (longer cooldown, bigger model), stop.
- **NO-GO**: no gap, flat mechanism correlations, G1 passed → write it up as "RL is schedule-invariant at small scale" with the evidence; still useful.

---

## 8. Analyses required at every stage (write `analysis/STAGE<k>.md` each time; include figures)

**After Stage 1 (data):** token counts per source, dedup/leak check between synthetic train/test, sample inspection (20 random examples per source), tokenizer stats.

**After Stage 2 (stable phase):** loss curves (train/val) per seed, confirm the WSD "plateau" shape, throughput, fp16 overflow count, LR-sweep justification.

**After Stage 3 (branches):**
- Val loss per arm (both validation sets), the G1 gate decision.
- **Sharpness**: Hutchinson Hessian-trace (20 Rademacher probes, 8 batches × 16 seqs, fp32 copy) and top eigenvalue (power iteration, 20 iters) on the pretraining loss, for every arm. Also on the RL-task loss.
- **Solution density** (Aleph Alpha): add Gaussian noise with relative scale σ ∈ {1e-3, 3e-3, 1e-2} to all weights, 20 draws; fraction of draws retaining ≥ 90% of task pass@1 and ≥ 90% of val-loss quality.
- **Output entropy** per token on 2k held-out prompts; calibration (ECE) of next-token predictions.
- **Pass@k curves** (k up to 64) per arm before any post-training.
- **Geometry**: ‖θ_B − θ_C‖, ‖θ_B − θ_A‖; loss along the linear interpolation A→B and C→B (11 points) — is B in the same basin, just deeper?
- **Spectra**: per-matrix singular-value spectra of A vs B (does cooldown concentrate weight into principal directions?).

**During/after Stage 4 (RL):**
- Reward, entropy, KL, length, repetition curves per arm (mean ± std bands over seeds); time-to-entropy-collapse per arm.
- Pass@k before vs after RL per arm (does RL expand or sharpen? cf. RL Excursions vs Yue et al.).
- RL-LR sweep table: show the gap is not an LR artefact.
- **Update geometry**: ΔW = W_after − W_before per matrix; fraction of ‖ΔW‖_F in the top-1% singular directions of W_before (cf. "RLVR learns off the principals"); compare arms.
- Mechanism scatter: Δ vs {trace, λ_max, solution density, starting entropy} with Spearman ρ.
- Forgetting: pretraining val loss after RL vs after SFT, per arm (cf. RL's Razor).

**After Stage 5 (SFT arms):** H1 table; SFT→RL vs direct RL on A and B.

**Final (Stage 6):** `RESULTS.md` with every table/figure, the H1–H6 verdicts, the GO/CONDITIONAL/NO-GO decision with reasoning, a limitations list, and `paper/` (NeurIPS-style LaTeX skeleton: abstract, intro, related work, setup, results, mechanism, discussion, limitations) with real numbers filled in where available.

Every analysis file ends with: *"What would change my mind"* — the one additional run that would most reduce uncertainty.

---

## 9. Budget plan (single-T4 hours; two arms per session halves wall-clock)

| Block | Runs | Each | Total |
|---|---|---|---|
| Track N LR sweep | 3 × 100M tok | 0.5 h | 1.5 |
| Track N stable | 3 seeds × 0.8B tok (50M model) | ~3.5 h | 10.5 |
| Track N arms B,B′,C,F + E(5 lengths) | 3 seeds × 9 × 0.2B | ~1 h | 27 |
| Track S branches B,C (0.5B tok, 135M) | 2 | ~6 h | 12 |
| Calibration + pass@k + sharpness/density for all arms | — | — | ~6 |
| GRPO, Track N: A,B,C,D × 3 seeds + LR sweep extras (A,B × 2 extra LRs × 3 seeds) + E (5) | ~35 runs | ~1 h (50M) | ~35 |
| GRPO, Track S: A,B,C,D + LR sweep on A,B | 8 | ~4 h | ~32 |
| SFT arms + SFT→RL | ~12 | 0.5–1 h | ~9 |
| **Total** | | | **~130 GPU-h ⇒ ~65 session-hours with 2 arms/session ⇒ ~2 account-weeks** |

If quota is short, cut in this order: E (keep 3 lengths), B′, F, Track S LR-sweep extras, the KL=1e-3 robustness runs. Never cut seeds.

---

## 10. Execution order (stages) and what "done" means

1. **Stage 0 — harness & verification** (1–2 days): §3 deliverables, smoke runs, throughput table, vLLM-on-T4 decision. Done = `STAGE0_REPORT.md` + a green 2-segment resume chain.
2. **Stage 1 — data** (1 day, CPU kernels): tokenized shard datasets + synthetic task corpus + test splits. Done = `analysis/STAGE1.md`.
3. **Stage 2 — Track N stable phase** (3 seeds) and Track S checkpoint acquisition/conversion. Done = 3 stable checkpoints + 1 SmolLM2 stable checkpoint on Kaggle datasets, `analysis/STAGE2.md`.
4. **Stage 3 — arms** + all pre-RL measurements, G1 gate. Done = `analysis/STAGE3.md` with the gate decision.
5. **Stage 4 — RL** on all arms (calibration first). Done = `analysis/STAGE4.md`.
6. **Stage 5 — SFT arms, SFT→RL, optional RL-then-anneal.** Done = `analysis/STAGE5.md`.
7. **Stage 6 — write-up.** Done = `RESULTS.md`, `paper/`, figures regenerable from logs.

Run stages 2→3→4 per seed as a pipeline so the queue never idles (seed 1's RL can run while seed 3's stable phase trains). Before every long launch, re-run the smoke mode on the exact SHA.

---

## 11. Related-work map — perspectives the paper must engage with

Read these (abstract + method + limitations at minimum) in Stage 0 and keep `paper/related_work_notes.md`
with one paragraph each: claim, setup, what it leaves open, how our design addresses it. Verify every arXiv
ID; mark anything you cannot verify as `[unverified]`. IDs marked ✓ were checked by the human.

**A. Why cooldown exists and what it does to the landscape**
- Hägele et al. 2024, *Scaling Laws and Compute-Optimal Training Beyond Fixed Training Durations*, arXiv:2405.18392 ✓ — short cooldown ≈ cosine; 1-sqrt form; interpolation of pre/post-cooldown checkpoints; use pre-cooldown checkpoints to continue training.
- Hu et al. 2024, MiniCPM / WSD, arXiv:2404.06395.
- Wen et al., ICLR 2025, *River Valley loss landscape*, arXiv:2410.05192 ✓ — stable phase oscillates across the valley and progresses along the river; decay drops to the valley floor.
- Dremov, Hägele, Kosson, Jaggi, ICLR 2026, *Training Dynamics of the Cooldown Stage*, arXiv:2508.01483 ✓ — cooldown-only analysis; β₂ matters; landscape visualisations.
- Bergsma et al. 2025, *Straight to Zero*, arXiv:2502.15938 [verify].
- Tian et al., ICLR 2026, *WSM: decay-free schedule via checkpoint merging*, arXiv:2507.17634 ✓; Li et al. 2025, *Model merging in pre-training*, arXiv:2505.12082 [verify] — merging ≈ synthetic decay (our arm D).
- Cohen et al. 2021 edge of stability, arXiv:2103.00065; Keskar et al. 2017 sharp minima, arXiv:1609.04836.

**B. Cooldown vs post-training plasticity (SFT evidence we extend)**
- Yano et al. 2026 arXiv:2603.16127 ✓; Aleph Alpha 2026 arXiv:2609.08966 ✓ (solution density; repetition failure; LR-sweep robustness; checkpoint selection for future training); Watts & Li et al. 2026 arXiv:2605.02105 ✓; arXiv:2604.13627 ✓.
- Springer et al. 2025, *Overtrained LMs are harder to fine-tune*, arXiv:2503.19206 [verify]; *Replaying pre-training data improves fine-tuning*, arXiv:2603.04964 ✓ (suggests initialising fine-tuning from pre-annealed checkpoints).
- Plasticity / warm-starting: Ash & Adams 2020 (arXiv:1910.08475), Dohare et al. 2024 Nature *Loss of plasticity*; continual pretraining re-warming: Ibrahim et al. 2024 arXiv:2403.08763, Gupta et al. 2023 arXiv:2308.04014 [verify].

**C. RL-specific perspectives (what RL does to a base model)**
- Bansal, Mohri, Qin, Alvarez-Melis, Kakade 2026, *RL Excursions during Pre-Training*, arXiv:2606.04272 ✓ — RL works from 4B tokens; direct RL on base *expands* pass@k, sharpening appears only after SFT; cosine schedule, no cooldown ablation (our gap).
- Wang et al. 2025, *OctoThinker*, arXiv:2506.20512 ✓ — stable-then-decay mid-training helps RL but confounded with CoT data (our arms isolate the schedule).
- Yue et al. 2025, *Does RL really incentivize reasoning beyond the base model?*, arXiv:2504.13837 [verify] — pass@k sharpening view.
- Cui et al. 2025, *Entropy mechanism of RL for reasoning LMs*, arXiv:2505.22617 [verify] — entropy collapse; starting entropy as exploration budget (our H3).
- Shenfeld et al. 2025, *RL's Razor*, arXiv:2509.04259 [verify] — on-policy RL forgets less than SFT (our forgetting comparison).
- Zhu et al. 2025, *The Path Not Taken: RLVR learns off the principals*, arXiv:2511.08567 [verify] — RL updates avoid principal directions (our update-geometry analysis; cooldown may change the spectrum).
- Kim et al. 2026, *Flat-RLVR*, arXiv:2610.29281 ✓ — flatness *during* RL; we study flatness of the *starting point*.
- Liu et al. 2025, *Understanding R1-Zero-like training / Dr. GRPO*, arXiv:2503.20783 ✓ — length-bias-free loss (our recipe).
- *Hyperparameter transfer for RL post-training*, arXiv:2612.02728 ✓ — how RL LR should scale (justifies our LR sweep).
- *Where RL Breaks*, arXiv:2610.25836 ✓ — RL from OLMo-2 stage-1 checkpoints (precedent for RL on pre-anneal checkpoints).
- ProRL, arXiv:2505.24864 ✓ — prolonged RL expands boundaries (why 300 steps may be too few; note as limitation).

**D. Measurement perspectives** — sharpness (Hessian trace/λ_max), solution density, interpolation/mode connectivity, entropy/calibration, update spectrum. Cite the origin of each metric.

**E. Threats to validity the paper must pre-empt** — data confound (OctoThinker), compute matching (arm C), optimizer-state reset (document), mini-cooldown length vs real release cooldowns, tiny-model scale, synthetic tasks, fp16 numerics, batch-size mismatch with the original SmolLM2 run, 300-step RL horizon, seed count.

---

## 12. Deliverables checklist

- [ ] Repo with `kaggle_harness/`, `train/` (pretrain, branch, merge), `rl/` (GRPO), `sft/`, `tasks/`, `analysis/`, `paper/`, `configs/`, `tests/` (CPU smoke tests), `STATUS.md`.
- [ ] `STAGE0_REPORT.md` and `analysis/STAGE1–5.md`, each with figures and a "what would change my mind" line.
- [ ] All checkpoints on Kaggle datasets with a manifest (`manifest.json`: arm, seed, SHA, tokens, val loss).
- [ ] `RESULTS.md` with H1–H6 verdicts, GO/CONDITIONAL/NO-GO, and the quota actually used per account.
- [ ] `paper/` skeleton with related-work notes covering §11 A–E.
- [ ] A one-page `NEXT_PHASE.md`: exactly which runs at 360M/1.7B, estimated GPU-hours, and estimated rental cost.

## 13. Communication protocol

- `STATUS.md` sections: *Done since last update / Running now (kernel ids, account, ETA) / Blocked / Needs human decision / Quota used per account this week / Next 48 h.*
- Stop and ask the human only for: money, account problems, a G1 failure after the doubled budget, or any result that forces changing a pre-registered rule. For everything else, decide, write the decision down, and continue.

Start with Stage 0 now.

## 14. Dated addenda (each adds to the spec; nothing above is edited)

- **2026-12-27, D4 (human): answer marker per track.**
  - Track N keeps `####`. Track S uses `Final answer:`, because FineMath (part of Track S's mix) writes `####` as a heading in 16% of its documents.
  - The verifier reads the marker from the task config.
  - Details: `analysis/STAGE1.md` § Track S answer marker.
- **2026-12-27, D1 (human): solution density.**
  - The task condition of §8 is implemented.
  - σ ∈ {0.03, 0.1, 0.3} (10 draws) is added beside the pre-registered σ.
  - Details: `configs/stage3/MEASURE_AMENDMENTS.md`.
- **2026-12-27, Q1 (human): extension X1 and analysis additions.**
  - Pre-registered in `configs/stage4/EXTENSIONS_PREREG.md`, before any step-300 eval.
  - H2 is still read on the pre-registered tasks.
- **2026-12-27, D3 (human): the exploratory off-the-shelf SmolLM2-135M RL is dropped.**
  - No task cell was in the calibration band. Track S is the controlled version.
