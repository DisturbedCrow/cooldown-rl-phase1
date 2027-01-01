# Phase 1.6 pre-registration: rules R10–R14, Part 1 (P1.1–P1.6), Part 2 (P2.1–P2.3), Part 3 (P3.1–P3.4)

**Written 2026-12-31 04:31–04:42 IST, before any Phase 1.6 GPU step** (the commit that adds this file is the first
Phase 1.6 commit; its time is in `git log`). Source: the human's prompt `claude-code-prompt-phase16.md` (2026-12-31).
Rules R10–R14 are the prompt's, copied verbatim; R1, R2, R3, R7, R9 apply verbatim from `configs/phase15/PREREG.md`
(R9's cap is replaced by this phase's: **≤ $60 Azure** without asking). Where the prompt leaves a detail open, the
**operational definition** below fixes it now, before any data. Changes after a part starts are dated amendments
(A34 onward) at the end of this file, each with the state of the data when it was made.

## What had been seen when this was written

- Every Phase 1 and Phase 1.5 result (`docs/PHASE15.md`, `analysis/phase15/ROBUST.md`, the review pack
  `docs/phase15/review/`): the forgetting tables (B − C at matched move under SFT and RL), the Hessian traces of the
  pre-RL models (Phase 1 Stage 3, 20 probes on `val_mix`), W5's k = 1 → 4 rise, the A30 probe. These are inputs.
- **No Phase 1.6 number of any kind**: no directional curvature c(g) or c(u), no quantised model, no k = 2/8 or
  negative-zeroed run, no 32-sequence `val_fwe` Hessian of any model.
- Facts checked 2026-12-31 04:00–04:30 that shape the designs (Hub `vivek008g/cooldown-rl-phase1-ckpts`, 3,981 files;
  `analysis/phase15/HUB.md`):
  1. **The W2 SFT finals of seeds 0–2 were never kept** (Kaggle lanes with `drop_checkpoints`, A15), except
     `p15-w2-n-s2-A-lr1e-4` and the `lr3e-4` A runs. W2y keeps seed 3's B and C (3e-5, 1e-4, 3e-4), not seeds 4–5.
     **No A or D SFT run exists on seeds 3–5.** P1.1's realised-direction curvature c(u) and P1.4's SFT directions
     need these finals, so P1.0 below re-executes the missing ones with checkpoints kept.
  2. **No X1 run (`rl-x1-n-s{0,1,2}-{A,B,C}`) and no D run at RL LR 3e-5 (seeds 0–5) has its step-300 optimizer
     state** on the Hub (`trainer_state.pt` was pruned in Phase 1, and not copied for the W6 D runs). The prompt's
     "resume from the step-300 checkpoint" is therefore not possible with the same optimizer state; see P3.0.
  3. The W5 finals of B@3e-5 k = 4 for seeds 0 and 1 are lost (their logs and on-run `loss.json` exist).
  4. **No A run on seeds 3–5 exists at any RL LR**; P3.1's A runs start from step 0.
  5. `HuggingFaceTB/SmolLM2-nanotron-ckpt` lists `1700M/pre-decay` and `360M/pre-decay` folders (P2.1 checks them).

## Lanes and accounts (the prompt's lane rule, as run)

- **Azure Spot only** (subscription quota, unchanged): southeastasia 24 vCPUs = **one A100 80 GB** (`crl-a100-01`,
  6 job slots) **or** six T4s; southcentralus 2 T4s (`crl-t4-01`, `-02`), centralindia 2 T4s (`crl-t4-03`, `-04`).
  No PAYG, no Marketplace, no quota request. Watchdog + puller (the queue, `tools/p16_dispatch.py`) run whenever a VM
  is up; a VM is deallocated (never deleted) within 15 min of its last job.
- **Kaggle:** the agent uses **one account (`first`)**, as in Phase 1.5 (the human's 2026-12-29 edit; one account,
  small jobs, never a wave spread across accounts). Its weekly quota resets Fri 2027-01-02 00:00 UTC; before that it
  has no GPU hours. **Colab:** only the human's own account and Abhinav Raj's (the human's 2026-12-27 decision), and
  only for jobs whose outputs reach the Hub. **RunPod:** not in this phase. **Azure ML low-priority T4 cluster**
  (24 cores, `t4-lp`): its outputs land in the workspace blob store, not on the Hub; it is used for a job only if
  the human approves a blob → Hub copy for this phase (asked 2026-12-31; not approved at the time of writing).
- **Lane rule and R14** (verbatim below) are enforced by the queue: every job carries its part and its order;
  a Part 3 job is never started on the A100 while a Part 1 or Part 2 job is queued or running there, and a T4 lane
  takes a Part 3 job only when no Part 1 job eligible for a T4 is waiting. Every hold of a Part 3 job because a
  Part 1/2 job took the lane is logged (`results/phase16/decisions.jsonl`, rule `R14`).
- **Hardware for RL.** P1.2's runs are T4 jobs; if every T4 lane is busy and an A100 slot is free with no other
  Part 1 work, a P1.2 run may start on an A100 slot (fp16 autocast both, the same code; G6 measured the
  hardware effect at +0.001/−0.003 pass@1). The device of every run is in its `config.json` and in every table.

## Common definitions (every Phase 1.6 item)

- **Models.** Track N pre-fine-tuning weights θ₀: `n-s<k>-<arm>.pt` (arm A = `n-s<k>-stable.pt`; D = the merge
  folder) from the public Kaggle weights datasets or the Hub, exactly as every Phase 1/1.5 job fetched them.
  **M42** = the prompt's set: seeds 0–2 × {A, B, B′ (`Bp`), C, D, E05, E10, E25, E50, F} (30) + seeds 3–5 ×
  {A, B, C, D} (12). **Extras** (labelled, never mixed into M42's tables): seeds 3–5 × {E05, E10, E25, E50} (12;
  for P1.6's six-seed dose–response) and Track S `s15-stable` (A_S), `s15-B`, `s15-C`, `s15-D` (4).
- **Checksums.** Every loaded θ₀ is hashed with `rl.policy.state_sha256`; for every fine-tuned run used, the run's
  `config.json` `run.init_sha256` must equal it, else the item stops with an error (never silently skipped).
  Every downloaded final's `model.safetensors` sha256 is recorded.
- **Loss sets.** `L32` = held-out FineWeb-Edu `val_fwe`, **32 sequences × 1,024 tokens**: `TokenStream(val_fwe, seed
  4242)` batches 0–1 × 16 rows, i.e. the first 32 of W1's 512 sequences (same tokens for every model; Track S: its
  `val_fwe` analogue, the FineWeb-Edu shard `smollm_fwe_dedup_000.bin` of its `val_mix`, as in A22). `L512` = W1's
  set (32 × 16 × 1,024, seed 4242) for `val_fwe`, `val_mix` and `tasks` (512 task examples). Every loss and every
  Hessian-vector product is fp32 with the math SDPA backend and TF32 **off** (`analysis.measure.common`).
- **Δ** = after − before on identical tokens (nats). **‖Δθ‖** = ‖θ_final − θ₀‖₂ over every trainable parameter in
  fp32 (the tied embedding once), recomputed from the weights (and checked against the run's logged
  `update_norm` to 1e-3 relative). **`kl_exact`** = `rl.klmeasure.greedy_kl` on the first 256 eval prompts
  (W1's definition). **pass@k** = `rl.passk_after` (64 samples, 512 eval problems, T = 1, `eval_seed` 0).
- **Frozen configs** for anything compared with earlier runs: group 8, 64 prompts, T = 1, ≤ 256 tokens, clip 0.2,
  KL 0, eval set and `eval_seed` 0, the hardened verifier, SFT recipe R8; main tasks
  `configs/stage4/task_config_track_n.json`, X1 `configs/stage4/task_config_x1.json`.
- **Names and folders.** Runs `rl-p16-<item>-n-s<seed>-<arm>-lr<lr>[-<variant>]` and `p16-<item>-...`; results under
  `results/phase16/<item>/<run>/`. Nothing under `results/stage*` or `results/phase15` is modified.
- **Decision log.** Every rule application appends one JSON line to `results/phase16/decisions.jsonl`
  (`time, rule, inputs, outcome, runs_affected`), written by `analysis/phase16/decide16.py` or the queue, never by
  hand.
- **Tests before paying.** Every new code path: CPU unit test → 10-step GPU smoke → the wave. Old configs must give
  byte-identical behaviour (regression tests on the CPU smoke case).

## Rules carried over (verbatim from Phase 1.5)

R1 (saturation; lockstep 300-step segments; cap 1,500), R2 (entropy collapse → one labelled rescue), R3 (LR grid
edge), R7 (replicate agreement), R9 (budget; cap here **$60 Azure** for Phase 1.6, spent + estimate checked before
each part and when a part's measured rate is > 1.5 × its estimate after its first 2 runs) — as written in
`configs/phase15/PREREG.md`, including their operational definitions.

## New rules (the prompt's text, verbatim), with operational definitions

**R10 — Curvature-measurement convergence.** Hutchinson trace: draw Rademacher probes until the relative standard
error of the trace estimate is **< 3 %**, minimum 64, maximum 512 probes; record N and the stderr. Directional
curvature c(g) = gᵀHg/‖g‖² along a gradient direction g: compute g on a fixed batch (SFT: 64 gold examples from the
train split, seed 0; RL: one GRPO batch of 64 prompts × 8 rollouts from θ₀ with group-mean advantages, rollout seed
0), then c(g) by one HVP in fp32. Repeat with an independent batch (seed 1); if the two c(g) differ by **> 10 %**,
double the batch and repeat once; report the mean and the spread. The loss used for H is the held-out FineWeb-Edu
loss (`val_fwe`, the forgetting metric), 32 sequences × 1,024 tokens, same sequences for every model.

*Operational.* H = the Hessian of the mean next-token CE on `L32` w.r.t. every trainable parameter (exact
double-backprop HVPs, `analysis.measure.curvature.hvp`). Probes: one CPU `torch.Generator` seeded 0, drawn tensor by
tensor in `named_parameters` order (identical probes, in the same order, for every model of one shape); after each
probe n ≥ 64, stop when stderr/|mean| < 0.03 (stderr = sd(ddof 1)/√n) or n = 512. **SFT batch s** = `sft.gold_examples`
of step 1 for seed s (`rl_batch(tasks, 64, s, 1)` with gold scratchpads, the main task config), g = ∇ of its mean
solution-token CE (R8's loss). **RL batch s** = the prompts of `rl_batch(tasks, 64, s, 1)`, 8 rollouts each from θ₀
at T = 1, ≤ 256 new tokens, HF `generate` backend, rollout seed `seed_of(s, "rollout", 1)` (rl.grpo's step-1
rollouts of RL seed s), rewards by the hardened verifier, Dr.-GRPO advantages (reward − group mean); g = ∇ of the
Dr.-GRPO loss at θ₀ (ratio 1, normaliser 64 × 8 × 256). Gradients and HVPs in fp32 without autocast. s ∈ {0, 1};
**spread** = |c₀ − c₁| / mean(c₀, c₁). If spread > 0.10: both batches are drawn again at **128** examples/prompts
(`rl_batch(tasks, 128, s, 1)`), and the doubled pair replaces the first in every analysis (the first pair is kept in
the JSON); no further doubling; a doubled pair still > 0.10 is reported with a flag. Reported: c₀, c₁, mean, spread,
‖g‖, batch size, and for RL the fraction of groups with non-zero advantage. **λ_max**: `curvature.top_eigenvalue`,
20 power iterations on the same H, seed 0, with `rel_change_last` and `residual_last` (descriptive; no convergence
rule). **c(u)** for a fine-tuned run: u = (θ_final − θ₀)/‖θ_final − θ₀‖ in fp32, c(u) = uᵀHu at θ₀ (one HVP), plus
cos(u, g_alg) with g_alg the model's seed-0 gradient of the run's algorithm type.

**R11 — Off-policy run health.** A k-run is **collapsed** if `entropy` < 0.005 on the last 50 steps **and** pass@1
at step 300 is more than 0.10 below its own step-0 pass@1, or if any loss/grad is non-finite. Collapse is a result
(log it, keep the run, report it in its own row). If k = 8 collapses on ≥ 2 of 3 seeds for an arm, do not add
k = 16; report the k at which the arm breaks. Never change LR, clip, group size or KL for a k-run to "make it work".

*Operational.* "entropy < 0.005 on the last 50 steps" = the mean of `steps.jsonl` `entropy` over steps 251–300
< 0.005; pass@1 = `eval.jsonl` `pass1`; "any loss/grad non-finite" = any step whose `loss` or `grad_norm` is null or
non-finite, or whose `skipped` > 0 (the GradScaler found an inf/nan gradient). **k = 16 (P1.2b)**: for an arm whose
k = 8 runs collapse on ≤ 1 of 3 seeds, k = 16 × seeds 0–2 is added (same design as k = 2/8); for an arm whose
k = 8 collapses on ≥ 2 seeds, nothing is added and the report says "breaks at k = 8". Applied once, when all six
k = 8 runs are finished.

**R12 — Smoke-test acceptance ladder (Part 2).** A 10-step GRPO smoke at a given model size passes if: no OOM, peak
GPU memory ≤ 76 GB on the A100 80 GB, `sync_err` ≤ 0.002 nats/token, no non-finite, rewards match a 10-step
HF-generation reference within sampling noise. On OOM, apply exactly this ladder, one step at a time, recording
each: (1) vLLM `gpu_memory_utilization` 0.30 → 0.20; (2) policy micro-batch halved (accumulation doubled; batch
semantics unchanged); (3) `max_new_tokens` eval chunking halved; (4) fp32 reference copy kept on CPU with on-demand
transfer for the KL term. If it still OOMs after (4), stop and report — do not change the algorithm (no LoRA, no
8-bit optimiser, no shorter completions).

*Operational.* Peak memory = `torch.cuda.max_memory_allocated` of the trainer plus vLLM's reserved share
(`nvidia-smi` peak `memory.used` sampled every 2 s, the larger of the two is reported). "Within sampling noise" =
the 10-step mean `reward_mean` of the vLLM run and of the HF-generation reference differ by less than
2 × √(s²_v/10 + s²_h/10) (s = the per-step sd of `reward_mean` in each run). `sync_err` is the logged
`sync_err` (`sync_check_every=5` in the smoke).

**R13 — Quantisation protocol.** Symmetric per-output-channel absmax int4 on every linear weight matrix (attention
and MLP), embeddings and norms kept in fp16, no calibration data, identical code for every model; measure Δ`val_fwe`
and Δ task pass@1 (greedy, 512 eval problems) after quantisation. One procedure, applied to all models; never tuned
per arm.

*Operational.* For every `nn.Linear` weight W (out × in) except the LM head when it is tied to the embedding (Track
N and Track S tie them; the LM head then *is* the embedding and stays fp16): per output row r, scale_r = max_j |W_rj|
/ 7 (a zero row keeps scale 1); q = clamp(round(W / scale_r), −7, 7) with `torch.round` (half to even); Ŵ = q ·
scale_r, stored in fp16. Every other tensor is cast to fp16. **Baseline** = the same model cast to fp16 with no
quantisation; Δ = quantised − baseline, both evaluated in fp32 math from their fp16 values. Δ`val_fwe` on `L512`
(also on `L32`); Δ pass@1 = greedy pass@1 on the 512 eval problems of the model's frozen task config (Track N main;
Track S its config), ≤ 256 new tokens, vLLM fp16 on the saved fp16 weights, the same backend for every model.

**R14 — Priority arbitration.** When two jobs compete for a lane, order is: Part 1 → Part 2 → Part 3; within a part,
the order listed in §3. Log every arbitration where a Part 3 job was held because a Part 1/2 job arrived.

## Part 1 — what Papers A and B need before 1.7B (priority 1)

### P1.0 — SFT finals with checkpoints kept (supporting runs for P1.1 c(u) and P1.4; A100)

The exact W2 recipe (`tools/p15_sft_job.py`, R8, 300 steps, eval every 25, the same `--set` values as the
original wave) at LR 3e-5 and 1e-4, with the final checkpoint pushed to the Hub:
- **re-executions** (same name with prefix `p16-sft-`, same seed and config as the original): A, B, C, D × seeds 0–2
  (23 runs; `p15-w2-n-s2-A-lr1e-4` is on the Hub and is used as is) and B, C × seeds 4–5 (8 runs). Each is a
  same-seed re-execution replicate of its original: its step-300 pass1, Δ`val_fwe` and `update_norm` are reported
  beside the original's (no rule; the analyses use the **original** runs' logged numbers and the re-execution's
  direction u, and say so);
- **new**: D × seeds 3–5 (6 runs) and A × seeds 3–5 (6 runs), the same recipe (they add points to P1.1's predictor
  and give P1.4 its D directions on seeds 3–5; A on seeds 3–5 is extra).

### P1.1 — Directional-curvature predictor at θ₀ (A100, no training)

For every model of M42 (and the extras, labelled): Hutchinson trace (R10), λ_max (20 iterations), c(g_SFT) and
c(g_RL) (R10, seeds 0/1 with the doubling rule), at θ₀, on `L32`. c(u) at θ₀ (R10 operational) for every fine-tuned
run of these models whose final exists: the W2 SFT runs at 3e-5 and 1e-4 (P1.0's re-executions or the originals
on the Hub), the W2x/W2y/A32 SFT finals on the Hub, every Track N RL final at RL LR 1e-5 and 3e-5 on the Hub
(Phase 1 seeds 0–2, W6 seeds 3–5) and at 7e-6, 2.6e-5, 1e-4 (A32/A33; extras), the W5 k = 4 finals on the Hub,
and every P1.2 final.

**Analysis** (`analysis/phase16/predictor.py`; every input read from the committed logs). Points = every Track N
fine-tuned run with a measured Δ`val_fwe` and ‖Δθ‖ at its end: SFT (Δ from `eval.jsonl` step 300 − step 0
`loss_val_fwe`, ‖Δθ‖ = `update_norm` at 300; W2, W2x, W2y, P1.0's new runs — re-executions are not extra points),
RL k = 1 (W1/W1b/W1c `loss.json`, ‖Δθ‖ = step-300 `update_norm`), RL k > 1 (W5, A31, P1.2; on-run `loss.json`).
**The pre-registered predictor is P = ½ · c(g_alg) · ‖Δθ‖²** with c(g_alg) the run's θ₀ mean c(g) of its type (SFT
runs: c(g_SFT); RL runs, any k: c(g_RL)). Comparators: Q_tr = ½ · (trace/d) · ‖Δθ‖² (d = number of parameters);
`kl_exact` (SFT: its step-300 eval row; RL: W1's / P1.3's measurement); ‖Δθ‖². Per algorithm (SFT, RL k = 1, RL
k > 1) and pooled: Spearman ρ (all points) and R² of the OLS fit log Δ`val_fwe` = a + b log X (points with Δ ≤ 0
excluded from the log fits only, counted and listed), for X ∈ {P, Q_tr, `kl_exact`, ‖Δθ‖²}, plus the fitted slope b
and the pooled residual by algorithm. The ratio **c(g)_B / c(g)_C per seed** (SFT and RL directions) against
trace_B / trace_C per seed. **c(u) vs c(g)**: per run c(u)/c(g_alg) and cos(u, g_alg); per algorithm the median and
range. Figures (`analysis/phase16/figs.py`): the **central figure** = two panels with the same points, Δ`val_fwe`
vs P (left) and vs `kl_exact` (right), log–log, one marker per algorithm (SFT ○, RL k = 1 △, RL k > 1 □), one colour
per arm (Phase 1.5's palette, E arms on one ramp), points with Δ ≤ 0 drawn at the axis floor with an open marker.

### P1.2 — Off-policy dose with mechanism control (T4 lanes)

`updates_per_batch` k = 2 and k = 8 for A@3e-5 and B@3e-5 × seeds 0–2 (12 runs: `rl-p16-k-n-s<s>-<A|B>-lr3e-5-k<2|8>`),
plus the mechanism control k = 4 with **negative advantages zeroed** for A and B × seeds 0–2 (6 runs:
`...-lr3e-5-k4-negzero`, new config key `advantage_clip_min=0.0`, default `None`; advantages are replaced by
max(A, `advantage_clip_min`) after the group-mean subtraction; `None` = unchanged). 300 batches, frozen config
otherwise, the main tasks, the T4 lanes (A100 only as the hardware rule above allows). R11 at the end of each run.
The existing k = 1 (Phase 1 `rl-n-s<s>-<A|B>-lr3e-5`) and k = 4 (W5 `rl-p15-w5-n-s<s>-A-lr3e-5-k4`, A31
`rl-p15-w5-n-s<s>-B-lr3e-5-k4`) complete the dose. **Every final → the Hub** (each run's `segment.json` and its
step-300 folder pushed by the lane; the queue checks the Hub before marking it done). Every final: `L512` losses
(on-run `loss.json`, W5's `post_measure`) + `L32` `val_fwe`, `kl_exact`, ‖Δθ‖, last-50-step entropy, pass@1/8/64
(`tools/p16_final_measure.py`, the same tools as W1).
**Analysis** (`analysis/phase16/offpolicy.py`): Δ`val_fwe`, ‖Δθ‖ and `kl_exact` vs k ∈ {1, 2, 4, 8} per arm with
per-seed lines; forgetting at matched ‖Δθ‖ between each k-run and the SFT runs of the same arm and seed (the
lowest-LR SFT run of that arm and seed whose step-300 `update_norm` ≥ the k-run's ‖Δθ‖, read on its 25-step grid
with `robust.interp_at`; none → "beyond the SFT range", listed); the negative-zeroed k = 4 against plain k = 4 per
arm and seed: ratio of Δ`val_fwe`, ratio of ‖Δθ‖, ratio of Δ`val_fwe`/‖Δθ‖². **Mechanism prediction** (reported,
no gate): "holds" for an arm iff Δ`val_fwe`/‖Δθ‖² of negzero ÷ that of plain k = 4 is < 0.5 on all 3 seeds. **Sign
test "B's rise with k exceeds A's"**: rise_X(k) = Δ`val_fwe`(X, k) − Δ`val_fwe`(X, 1), d = rise_B − rise_A for each
(seed, k ∈ {2, 4, 8}): one-sided sign test over the 9 pairs and per k over 3 seeds; beside it, per seed, the
difference of the OLS slopes of log Δ`val_fwe` on log₂ k (B − A).

### P1.3 — `kl_exact` and forgetting on every existing k = 4 final (A100)

For each W5/A31 k = 4 final on the Hub (7: A@3e-5 × seeds 0–2, B@1e-5 × seeds 0–2, B@3e-5 seed 2): `kl_exact` (256
eval prompts, W1's tool) and Δ`val_fwe` on `L512` and `L32` against θ₀. Table: k = 1 vs k = 4 for the same
arm/seed/LR, `kl_exact`, Δ`val_fwe`, ‖Δθ‖ side by side (k = 1 from W1).

### P1.4 — Probe with SFT directions and the D arm (A100)

`tools/p16_probe.py`, loss only. Per seed s: bases X = θ₀ of B, C, D (seeds 0–5) and A (seeds 0–2); directions
d_Y^T = θ_final − θ₀ of arm Y's run of type T ∈ {SFT 3e-5, SFT 1e-4, RL 3e-5} (SFT: P1.0 / the Hub originals;
RL: Phase 1 seeds 0–2, W6 seeds 3–5; Y ∈ {B, C, D}, plus A on seeds 0–2). For every ordered pair (X, Y) of the
seed's arms (B, C, D; A added on seeds 0–2) and t ∈ {1, 2}: ΔL(X + t·d_Y^T) = L(θ₀_X + t·d_Y^T) − L(θ₀_X) on `L512`
`val_fwe`. The diagonal X = Y is the own direction. **Random control**: for each seed and type T, 8 Gaussian
directions r_i (CPU generator seeded 4242 + 100·s + i, i = 0..7, the same draws for every base), each scaled to
n_T = the mean ‖d_Y^T‖ over the seed's arms; ΔL(X + t·r_i) for every base X and t ∈ {1, 2}; reported as the mean over
the 8 draws and their sd. **Analysis** (`analysis/phase16/probe16.py`): for every shared direction d = d_Y^T and t,
the ratios ΔL(B + t·d)/ΔL(C + t·d), ΔL(B + t·d)/ΔL(D + t·d), ΔL(D + t·d)/ΔL(C + t·d), and the same for the random
mean; per-seed one-sided sign tests (B > C, B > D) and a two-sided sign test for D vs C, per (T, t, Y) and pooled over
Y. **Prediction** (reported, no gate): ΔL(B + t·d) > ΔL(C + t·d) ≈ ΔL(D + t·d) for every shared d. Reading per
(T, t): "holds" iff B > C and B > D on every seed for every Y, and D − C is positive on ≤ 4 of 6 seeds and negative on
≤ 4 of 6 seeds for every Y (no consistent sign).

### P1.5 — 4-bit quantisation robustness (A100)

R13 on A, B, C, D × seeds 0–5 (24), B′, F, E05, E10, E25, E50 × seeds 0–2 (18), Track S A_S, B_S, C_S, D_S (4);
extras E05–E50 × seeds 3–5 (12, labelled). Report Δ`val_fwe` and Δ pass@1 per arm (mean ± sd), Spearman of Δ`val_fwe`
(and of Δ pass@1) against the P1.1 trace across all Track N models (M42 + extras, seeds as points), and the paired
B − C, B − D, C − D per seed (paired one-sided/two-sided t and sign test, n = 6). Prediction (Paper B, reported, no
gate): D ≈ C < B in quantisation loss.

### P1.6 — Refresh the Phase 1.5 figures that Paper A reuses

`analysis/phase16/figs.py`: dose–response (forgetting per move, Δ`val_fwe`/‖Δθ‖², vs the P1.1 trace; 10 arms ×
6 seeds where seeds 3–5 exist, else 3; SFT 1e-4 and RL 3e-5 panels); matched-move B/C/D/A under SFT and RL (robust.py's
numbers, with D and A added where their runs exist); the probe (P1.4); same colours and markers as P1.1's central
figure. `docs/PHASE16.md` §A holds every number these figures show (generated, never typed).

**Part 1 is green** when P1.1–P1.6 are reported with their numbers in `docs/PHASE16.md` and STATUS, and every new
final is on the Hub.

## Part 2 — 1.7B readiness report (A100). No matrix runs.

- **P2.1** as the prompt: the Hub record of `HuggingFaceTB/SmolLM2-nanotron-ckpt` `1700M/pre-decay` and
  `360M/pre-decay` (revision sha, step, `config.yaml` batch = `micro_batch_size × batch_accumulation_per_replica ×
  dp × sequence_length`, peak LR, schedule); conversion with `tracks_s/convert_nanotron.py` (the Track S path);
  verification: `val_fwe` loss of the converted model against the released model's loss on the same shards within
  0.02 nats — the "released model" = `HuggingFaceTB/SmolLM2-1.7B-intermediate-checkpoints` (or `-360M-`) at the same
  step if that repo has it, else the nanotron model's own loss computed in fp32 from the unconverted bf16 tensors
  by an independent re-implementation of the forward (stated which); plus 20 greedy generations of fixed prompts
  read for sanity (text in the report).
- **P2.2** smokes (R12) at 360M then 1.7B: 10-step GRPO (Track-S-style frozen config, 64 placeholder GSM8K-style
  problems with the `Final answer:` marker), 10-step SFT, a 16-probe Hutchinson trace, one directional HVP, one
  `val_fwe` measurement, lm-eval MMLU (100) + HellaSwag (200) + ARC-easy (200). Recorded: peak memory, s/step GRPO
  (gen/train), s/step SFT, s per HVP, s per eval, `sync_err`.
- **P2.3** cost sheet from the measured rates (the prompt's matrix at 1.7B and 360M, one A100 and two GPUs), in
  STATUS under "Needs human decision: second GPU for the 1.7B matrix?", and stop there.

## Part 3 — Paper C completion (priority 2; T4 lanes behind Part 1)

**P3.0 — runs without a step-300 optimizer state (fact 2 above).** The prompt's extensions resume the same optimizer
state; for X1 and D it does not exist. Following Phase 1.5's precedent for the same situation (A1, decided by the
human in A4: W3c re-ran its runs from step 0), every Part 3 run is a **fresh run from its pretrained init with
the same config as its Phase 1/1.5 run** (same seed, LR, task config; `steps=1500`, `keep_every=300`, full
checkpoints with optimizer state kept and pushed at every boundary), run in 300-step segments in lockstep within its
comparison set. Its step-300 values against the original's are a same-seed re-execution replicate (reported with R7,
exploratory). `init_sha256` of each re-run must equal the original run's. This is flagged in STATUS "Needs human
decision" (option: resume the step-300 weights with a fresh AdamW state instead, cheaper, a different procedure);
until the human answers, the re-run design above is used, and the Part 3 queue order makes the X1 and D runs start
last.

- **P3.1** A × seeds 3–5 at RL LR 3e-5 (`rl-p16-c-n-s<s>-A-lr3e-5`, 0 → 1,500 under R1 with the existing
  `rl-p15-w6-n-s<s>-B-lr1e-5` and `-C-lr3e-5` as the set's other arms; R1 is applied at each boundary to the
  three-arm seed means of seeds 3–5; B and C are not re-run). Then six-seed B − A, C − A, B − C at 1,500 (W3c seeds
  0–2 + these), paired CIs (t, n − 1), and the deduction test (B − A) − (C − A) = B − C with its CI.
- **P3.2** X1 A@3e-5, B@1e-5, C@1e-5 × seeds 0–2 (`rl-p16-x1-...`, P3.0), R1 + R2 at every boundary, cap 1,500; X1 gap
  curves; B's lead at 300 is reported as "closes", "persists" or "is unsaturated at the cap", in those words: closes =
  R1 stopped the set (or the cap) with |B − A| and |B − C| ≤ 0.03 at the saturation step; persists = R1 stopped it
  with a gap > 0.03; unsaturated = the cap reached with a pair not settled (R1's text).
- **P3.3** D@3e-5 × seeds 0–5 (`rl-p16-d-...`, P3.0), 300 → 1,500 under R1 (the set = D alone against its own
  flatness; D − B pairs use the existing B@1e-5 runs at 1,500: W3c seeds 0–2, W6 seeds 3–5); D − B TOST at D's
  saturation step, margin ±0.02 (R5's computation, once, 6 seeds).
- **P3.4** (A100, only when Parts 1–2 have nothing queued): for the step-1,500 finals of A, B, C on the Hub (seeds
  0–5 where they exist; `rl-p15-w3c-n-s2-C-lr3e-5` has none and is listed): Δ`val_fwe` (`L512`, `L32`), `kl_exact`,
  pass@1/8/64; table step 300 vs 1,500 per arm.
- **Optional** (only if every lane would otherwise be idle): (a) pass@64 on the five OOD kinds for all 42 Track N
  models with binomial CIs, Spearman vs dose and vs task-token entropy; (b) Track S A_S 1,500 → 3,000 under R1.

## Money (R9; Azure retail Spot 2026-12-29: T4 $0.164–0.179/h, A100 80 GB $0.970/h)

Estimates (measured Phase 1.5 rates; written to STATUS before each part):

| item | runs | rate | estimate |
| --- | --- | --- | --- |
| P1.0 SFT | 43 × 300 steps | A100 slot ≈ 0.2 h each, 5 in parallel | ≈ 2 A100-h ≈ $2 |
| P1.1 θ₀ curvature | 58 models × (64 probes + 20 power + ~6) HVPs on `L32` | ≈ 3.5 s/HVP (4090 Stage 3: 14 s per 131k tokens) | ≈ 6 A100-h ≈ $6 |
| P1.1 c(u) | ≈ 150 finals | download + 1 HVP | ≈ 1 A100-h ≈ $1 |
| P1.2 | 18 T4 runs (k = 2: 1.4 h, k = 8: 3.8 h, negzero: 2.3 h) + 18 measurements | W5 k = 4: 6 s gen + 4.5 s per update | ≈ 45 T4-h + 1 A100-h ≈ $9 |
| P1.2b (if R11 adds k = 16) | ≤ 6 × 6.5 T4-h | | ≤ $7 |
| P1.3 + P1.4 + P1.5 | 7 + ≈ 1,800 loss evals + 58 × 2 quantised evals | | ≈ 4 A100-h ≈ $4 |
| Part 2 | conversions + smokes | | ≈ 5 A100-h ≈ $5 |
| Part 3 | 3 + 9 + 6 runs × 1,500 steps (P3.0) | T4 k = 1 ≈ 15 s/step; X1 ≈ 26 s/step | ≈ 160 T4-h ≈ $28 (less on Kaggle from Jan 2) |
| **Total** | | | **≈ $55–62** — at the cap; Part 3 on Azure is started only if spent + Part 3's remaining estimate ≤ $60, else its rest waits for Kaggle and the human is asked |

## Amendments

**A34 (2026-12-31 04:53 IST, before any Part 3 GPU step; no Part 3 data exists; Part 1's GPU smoke of P1.2 is running, no
Phase 1.6 result has been read).** Operational detail of Part 3's segments, as Phase 1.5's A4 (the human's decision for
W3c): every Part 3 run is **one job to 1,500 steps** (`steps=1500`, `keep_every=300`: full checkpoints with the
optimizer state at every 300-step boundary, pushed to the Hub with the run), and R1 and R2 are applied at each
boundary (300, 600, …) to the logged curves of the comparison set, in lockstep (the set's seed means at the same
boundary). A run that continues past its set's saturation step adds data after it that no Part 3 comparison uses
(every Part 3 comparison is read at the saturation step); R2's rescue, if triggered, resumes the boundary checkpoint as
written in R2. A run cut by the lane's time limit resumes from its newest checkpoint (same optimizer state).

**A35 (2026-12-31 05:11 IST; data state: P1.2's GPU smoke passed, its first 4 runs are at their first steps; no Part 1
measurement exists).** The A100 (`crl-a100-01`, southeastasia) has failed every Spot allocation since 04:44
(`OverconstrainedZonalAllocationRequest`). Lane change only, no design change: Part 1 **cmd jobs whose outputs are
small files and never a checkpoint** — P1.1's θ₀ curvature (`p16-curv-*`) and P1.5's quantisation (`p16-quant-*`),
each preceded by its own GPU smoke (`p16-curv-smoke`, and a new one-model `p16-quant-smoke`) — may run on the Azure ML
low-priority T4 cluster used in Phase 1.5 (A14; `tools/p16_aml.py`; separate 24-core quota). Their outputs are read
from the workspace blob store with `az storage blob download` (no SAS, nothing copied to the Hub), and each result
folder records its lane and GPU (`lane.json`). On a T4 the vLLM memory share is 0.30 (engineering; A100 0.08). The
quantities are fp32 (TF32 off) and identical in definition on either GPU; differences are fp32 rounding. A job given to
an Azure ML lane is held from the VM queue until its result is collected or the lane fails. Jobs that need the
checkpoint store or the Kaggle token (P1.0 SFT, c(u), P1.3, P1.4) stay on the VM queue.

**A36 (2026-12-31 15:47 IST; data state: Part 3 has started on the VM T4s (P3.1 A seeds 3–4 at their first steps); no Part 3
result exists).** The human approved a short-lived read-only SAS for the Azure ML blob store (as Phase 1.5's W8), so
Part 3 runs may also run on Azure ML low-priority T4 lanes (Phase 1.5's lane script, `tools/p15_aml_lane.py`: one
node per run, logs synced every 5 min and every 300-step boundary checkpoint with its optimizer state, a preempted lane
resumes from its newest synced boundary). A finished run is copied from the blob store to the Hub (`runs/<run>/`:
logs and every boundary checkpoint) by `tools/p16_blob_to_hub_vm.py` on `crl-t4-01`, which reads the SAS from a file
written there directly (never printed, logged or committed; deleted when the copies are done), and is then collected
from the Hub like a Colab lane's run. Same recipe, code and seeds as the VM lanes; the lane is recorded per run. The
six P3.3 D runs move to these lanes (their Colab lanes cA/cB, never started, are withdrawn); X1 seeds 0–1 stay on
the Colab lanes cC/cD (released back to the VM queue if not started).

**A37 (2026-12-31 18:04 IST; data state: P2.1 360M converted (layout check passed, `val_fwe` −0.0002 nats against
`step-2080000`); the first 360M smoke ran on Track S's synthetic tasks: reward 0 on all 10 steps, `sync_err` 0.0030 and
0.0026 at steps 5 and 10, the HF-generation reference crashed in sampling with "probability tensor contains inf/nan" —
the fp16 autocast of the pipeline overflows the bf16-trained SmolLM2-360M).** P2.2's prompt set was meant to be
GSM8K-style with the `Final answer:` marker; the first smoke used Track S's synthetic set instead (my deviation; its
results are kept and reported). Added (no change for any earlier kind or config): a file-backed task kind `gsm8k`
(`configs/phase16/gsm8k_placeholder.json`: rows 0–63 of `openai/gsm8k` main train and test, `<<…>>` annotations removed,
the answer after `####`), config `configs/phase16/task_config_p2_gsm8k.json` (4-shot prefixes from the train rows), and
a second smoke per size (`p16-p2-gsm-360M`, `-1700M`: the same 10-step GRPO with its HF reference and 10-step SFT,
eval on the 64 test rows). R12 is applied to both smokes as written; the fp16 findings (overflow, `sync_err`) are
reported as readiness findings: R12's ladder covers OOM only, and a dtype change (bf16 on the A100) is a recipe change
for the human (§5), not taken here.

**A38 (2026-12-31 19:30 IST; data state: P1.1 θ₀ curvature finished for 58 models; the predictor pool has 222 points, none
initialised at s-D).** Defect found in the R10 measurements: transformers 5.25.1 swaps hub kernels into a model loaded
by `from_pretrained` unless `USE_HUB_KERNELS` is off, and the hub SiLU kernel's backward has no autograd kernel, so
double backprop through it returns zero and an HVP silently drops every path through an MLP activation. It touches
only models stored as HF safetensors directories: of the θ₀ set that is `hub:s15-D` (the Track S merge arm; every
other θ₀ is a `ckpt.pt`, loaded without kernels), plus the converted SmolLM2-360M/1.7B of Part 2. Evidence:
`curv-s-D` has trace 81.7 against 1,110–1,233 for s-A/B/C, MLP-block trace 0.20 against 174–219, λ_max 1.17 against
about 140; on the A100, v^T H v of s15-D was 76.0 by double backprop against 861.8 by a central difference of
first-order gradients; s15-B, hub:n-s4-E10 and n-s4-D.pt matched the difference to 2e-5. Fix: every process that
computes an HVP sets `USE_HUB_KERNELS=0` before loading, refuses a kernelized model, and checks v^T H v against the
central difference on the first loss piece (relative error ≤ 1%, else the job stops), recorded as `hvp_check` in
each θ₀, c(u) and Part 2 curvature record. Training and generation keep their defaults. The two affected results
are kept for audit and excluded by `configs/phase16/invalid_results.json` (read by the analyses); re-measured as
`p16-curv-theta0-sD` and `p16-p2-recurv-360M` (and the 1.7B smoke's curvature item, re-run with the smoke). No
c(u) item is affected (all c(u) θ₀ are Track N `ckpt.pt`). The P1.1 pooled numbers are unchanged by the exclusion
(the same 222 points).

**A39 (2026-12-31 23:28 IST; data state: every Colab lane stopped after one 300-step segment ≈ 18:25 — X1 s1 B, s2 A, s2 B,
s2 C at step 300 on the Hub with their optimizer state, s0 A, s0 B, s0 C, s1 A, s1 C at step 0; no X1 pass@1 read).**
The human's decision (23:2x, "use azure ml ones"): P3.2's X1 runs leave Colab. On the six Azure ML low-priority
T4 nodes (freed by P3.3's D runs): s1 B, s2 A, s2 B, s2 C resume from their newest Hub checkpoint with
`trainer_state.pt` (`tools/p16_hub_seed.py`, the Colab lanes' own restore), and s0 A, s0 B start from step 0;
s0 C, s1 A, s1 C run on the Azure T4 VMs through the queue once P1.2's k = 16 runs free them (Part 3 stays on T4s).
Same GPU type throughout (T4), same configs, same 1,500-step cap; the code differs from the Colab segments' pin only
by additions no X1 run uses (the `gsm8k` task kind, an SFT marker guard). Checkpoints in the Azure ML blob store reach
the Hub by the read-only SAS copy (A36). The Colab lanes must not be reconnected (two writers for one run). Spend:
the pre-registered X1 estimate (≈ 100 T4-h ≈ $17 for 9 runs) takes the phase to about the $60 cap; the human
approved the move knowing it may pass it.

**A40 (2026-12-31 23:34 IST; the human: "do it fast in parallel, we do not have this much time").** (1) Part 2's last two
1.7B smokes take the A100 now: P1.2's two k = 16 runs there (s1 A, s2 A) were stopped at their step-94 checkpoints
and resume on the A100 after the smokes; Part 1's end is set by the four k = 16 runs on the T4s (≈ 05:00), which
the resumed runs still meet. (2) The three X1 runs queued for the Azure T4 VMs (s0 C, s1 A, s1 C) may also take the
A100 once Parts 1 and 2 have no open work (R14's rule); the prompt's "T4 lanes only" for Part 3 is relaxed for these
three at the human's instruction. RL runs of this model have run on both the A100 and the T4s since Phase 1.5; the
GPU of each run is recorded with its results. No new Azure capacity was found (other regions allow 3 Spot cores, a
T4 VM needs 4; the Azure ML low-priority quota is 24 of 24 cores).

*A39.1 (23:44):* the first resumed lane (s1 B) stopped at once: `rl.grpo` refused the step-300 checkpoint because
the run identity includes the init path (`/content/p16/weights/...` on Colab, `/tmp/prerl/weights/...` on Azure ML;
the init's sha256 is the same). The four resumed runs now run with the Colab work folder `/content/p16` on their
Azure ML nodes (`p15_aml_lane.py submit --work`), so their identity is unchanged; lanes p16x1–p16x4 were replaced by
p16x1r–p16x4r. No step was trained twice and no checkpoint was changed.

**A41 (2027-01-01 01:31 IST; the human: "use all gpus").** Once Part 2's two memory-measured 1.7B jobs (the GSM8K smoke and
the curvature at micro-batch 1) are done, the A100 runs up to five RL runs at once (was two): P1.2's two paused
k = 16 runs and the three X1 runs not on Azure ML (s0 C, s1 A, s1 C), whose Part 3 hold on the A100 is lifted
(extends A40). Each A100 RL run keeps vLLM at 0.06 of the GPU (a non-identity key, as before). Part 2's lm-eval
shares the A100 (its memory is not a readiness measurement; the GRPO/SFT/curvature steps keep the GPU to themselves).


**A42 (2027-01-01 13:33 IST; data state: all six P1.2b k = 16 runs finished, R11 healthy on all six, their on-run
Δ`val_fwe` (L512) already in OFFPOLICY.md's table; 8 of the 9 X1 runs finished).** (1) R11 added the six k = 16 runs
(`23_p12b_k16.json`) but not their final measurement, so k = 16 had no `kl_exact` or L32. The six get the k = 2/8
measurement job, unchanged (`24_p12b_measure.json`, `configs/phase16/fm_plan_k16.json`, `tools/p16_final_measure.py`,
A100). (2) P1.2's sign test stays the pre-registered one (k ∈ {2, 4, 8}, 9 pairs) and its slopes stay on k ∈ {1, 2, 4,
8}. OFFPOLICY.md adds beside it, marked P1.2b and reported with no gate: the k = 16 rise pairs, the sign test over the
12 pairs with k = 16, k = 16 per k, and the slopes on k ∈ {1, 2, 4, 8, 16}. (3) P3.2's R2 input (pre-RL pass@64 on X1,
all 9 inits, Azure ML lane `aml16-x1`, finished 2026-12-31) was collected with 2 of its 9 `passk_after.json`
files: `az storage blob download-batch` stopped at the mount's zero-length folder blobs. The 7 others were downloaded
from the same blob folder, not re-measured; `tools/p16_aml.py` now downloads one file at a time. PAPERC.md also
reports whether each X1 run's `run.init_sha256` equals its Phase 1 X1 run's (P3.2's check).

*A42.1 (13:43):* the A100 could not be started (no Spot capacity for Standard_NC24ads_A100_v4 in southeastasia, every
round from 13:33). The six k = 16 measurements may run on either GPU type (job `gpu` null); of the 18 k = 2/8/negzero
measurements 14 ran on the A100 and 4 on Azure ML T4 nodes. `fm.json` records the host of each; OFFPOLICY.md's
"measured on" column shows it. G6's hardware effect on pass@1 was
+0.001/−0.003.
