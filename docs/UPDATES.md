# Does skipping the LR cooldown make base models easier to improve with RL? — Phase 1, 1.5 and 1.6 updates

*Last updated: 2026-12-31 16:55 (IST). Code: [github.com/DisturbedCrow/cooldown-rl-phase1](https://github.com/DisturbedCrow/cooldown-rl-phase1). Every number below links to a committed log or a script that regenerates it.*

## Phase 1.6 (started 2026-12-31 04:31 IST): the last small-scale runs before 1.7B

*Status: `STATUS.md` (top section). Pre-registration: [configs/phase16/PREREG.md](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/configs/phase16/PREREG.md) (rules R10–R14, Part 1 P1.0–P1.6, Part 2 P2.1–P2.3, Part 3 P3.0–P3.4; written 04:31–04:42, before any Phase 1.6 GPU step). Papers A and B (curvature × move; "merge, don't anneal") are reported on this page; Paper C (the pre-registered null) has its own Notion page.*

**2027-01-01 02:19 IST — Part 2 done: the 1.7B readiness report and cost sheet; a decision for the human.**
- **Cost ([COST.md](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/phase16/COST.md)):** the 1.7B matrix ≈ 323 A100-h ≈ $313 (≈ 13.4 days on one A100, ≈ 6.7 days on two GPUs); at 360M ≈ 93 A100-h ≈ $90 (3.9 / 1.9 days). The 2B-token branches dominate (1.7B: 158 A100-h at a lower-bound rate of 7,024 tok/s; re-measure queued).
- **One A100 is not enough for 1.7B under R12:** GRPO with GSM8K-style prompts runs only at vLLM 0.20 and peaks at 80.6 GB (limit 76); the HF-generation reference and SFT at micro-batch 16 run out of memory; with vLLM on a second GPU the trainer alone used 66.3 GB. Recommendation: two GPUs.
- **The fp16 recipe:** SmolLM2-360M overflows fp16 (hidden states up to 78,800 > 65,504); 1.7B fits with 1.4× headroom; bf16 matches fp32 at both. A bf16 recipe is the human's call. vLLM `sync_err` 0.0022–0.0028 (limit 0.002).
- **1.7B rates:** GRPO 87.6 s/step with GSM8K prompts (generation 41.5 s, training 46 s); curvature 84.5 s per HVP at micro-batch 1 (16-probe trace 2,361 ± 31); GSM8K eval 1.9 s per problem.

**2027-01-01 01:02 IST — Paper C's D test is in: D is equivalent to B; X1 now runs on Azure ML.** (spend ≤ $42.55 of $60)
- **P3.3 complete (6 seeds; [PAPERC.md](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/phase16/PAPERC.md)):** R1 says the D runs saturate at step 600; the pre-registered D − B TOST at step 600: mean pass@1 difference +0.0008, 90% CI [−0.0113, +0.0129]: **equivalent**.
- **P3.1 complete (6 seeds):** pass@1 B − A +0.076 ± 0.026 at step 300 (6/6 seeds > 0), +0.019 ± 0.006 at 1,500 (6/6); C − A +0.054 → +0.028 ± 0.016; B − C +0.022 → −0.008 ± 0.012 (2/6 > 0). Not saturated at the 1,500 cap.
- **P3.2 X1:** every Colab lane had stopped after one segment; at the human's call (A39) the runs moved to the six Azure ML nodes — four resume from their Colab step-300 checkpoints with the optimizer state (first one confirmed: step 363 at 00:14), two start at 0; the other three take the first free T4 (or the A100 after Parts 1–2, A40).
- **Part 2, 1.7B (clean run alone on the A100):** GRPO with vLLM 27.4 s per step (generation 12.7 s, training 14.9 s), device memory at most 72.8 GB (R12: ≤ 76 GB), no non-finite update, `sync_err` 0.0028 (R12: ≤ 0.002, fails); SFT finite, 0.75 s per step. The R10 curvature needs micro-batch 1 at 1.7B (micro-batch 2 ran out of memory at 79 GB once the hub kernels were off).
- **Infrastructure:** three more evictions (A100 twice, two T4s), all resumed; four bugs of mine fixed (listed in STATUS).

**2026-12-31 22:00 IST — Paper C's first six-seed numbers; fp16 cannot train SmolLM2-360M; the A100 is out of capacity.** (spend ≤ $37.42 of $60)
- **P3.1 (5 seeds with all three arms; seed 5's A run is still going; [PAPERC.md](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/phase16/PAPERC.md)):** pass@1 gap B − A +0.070 ± 0.024 at step 300 (5/5 seeds > 0), +0.020 ± 0.006 at 1,500 (5/5); C − A +0.052 → +0.031 ± 0.016 (5/5); B − C +0.019 → −0.011 ± 0.012 (1/5 > 0 at 1,500). R1 at 1,500: "cap reached: not saturated". Paper C's own page has the details.
- **Part 2 readiness (diagnostic, recipe unchanged):** a forward pass of SmolLM2-360M in fp32 reaches a hidden-state magnitude of 78,800, above fp16's limit of 65,504; under the recipe's fp16 autocast the `val_fwe` loss is NaN, while bf16 gives 2.5637 against fp32's 2.5634. At 1.7B the peak is 46,700 and fp16 matches fp32 (loss 2.1573), but with 1.4× headroom. This explains the 360M smokes (SFT loss NaN on GSM8K, every GRPO update skipped). A bf16 recipe is the human's call (A37).
- **1.7B smoke (Track S tasks):** GRPO with vLLM ran 10 steps with no OOM and no skipped update, peak 69,432 MiB; R12 fails on `sync_err` 0.0028 / 0.0026 (limit 0.002); its reward check is uninformative (both backends 0 on tasks the base model cannot solve).
- **Infrastructure:** the A100 was evicted at 21:39 and southeastasia has no Spot A100 capacity since; a leftover process (15 GiB) invalidated the first 1.7B GSM8K smoke (excluded, re-queued); the queue and Part 2 tools now prevent both the leftover and a job starting beside a Part 2 step.

**2026-12-31 19:32 IST — P1.4 and P1.2's k = 8 complete; a curvature defect found and fixed.** (spend ≤ $33.25 of $60)
- **P1.4 complete (6 seeds; [PROBE16.md](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/phase16/PROBE16.md)):** the pre-registered reading is **"does not hold"** for all six (direction type, t) cells. B forgets more than C and D on every seed in nearly every cell (exceptions: SFT 3e-5 at t = 1, directions from B: B > C on 2 of 6; from D: 5 of 6). What breaks the reading is D vs C: the rule wanted no consistent sign, but D forgets less than C on 6 of 6 seeds in most cells (mean D/C 0.40–0.90). Same direction as P1.5: D is more robust than C, not equal to it.
- **P1.2 k = 8 complete, all healthy (R11):** Δ `val_fwe` A 0.286 / 0.463 / 0.393, B 0.259 / 0.477 / 0.432 (seeds 0–2). Sign test "B's rise exceeds A's": 7 of 9 (seed, k) pairs, one-sided p 0.090 (k = 2: 3/3, k = 4: 2/3, k = 8: 2/3) ([OFFPOLICY.md](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/phase16/OFFPOLICY.md)). R11 found no collapse at k = 8, so it added k = 16 for both arms (6 runs, now on the T4s).
- **Defect (A38):** with transformers 5.x, models stored as HF safetensors directories load with hub kernels, and double backprop through the hub SiLU kernel returns zero, so their Hessian-vector products were wrong. Affected: one θ₀ record, `s-D` (trace 81.7 against 1,110–1,233 for the other Track S arms; on the A100 vᵀHv 76.0 against 861.8 by finite differences), and Part 2's curvature smoke. A scan of all 146 curvature records finds no other case. P1.1's pooled numbers are unchanged (no run in its 222 points starts from `s-D`). Every curvature job now turns the kernels off and checks vᵀHv against a central difference before measuring; `s-D` is re-queued.
- **Part 2 (A37):** the first 360M smoke used Track S's synthetic tasks instead of GSM8K-style prompts (my deviation): reward 0 on all 10 steps, vLLM `sync_err` 0.0030 / 0.0026 (R12 limit 0.002), and the HF-generation reference overflowed in fp16. A 64-problem GSM8K placeholder set with 4-shot prompts and the `Final answer:` marker is added; the smokes are re-queued. The fp16 findings go to the readiness report (a bf16 switch is a recipe change for the human).
- **Part 3:** X1 step 300 on the Hub for 4 of 9 runs (Colab lanes cE–cH); lanes cC and cD disconnected before their first push. A seeds 3–5 (VM T4s) and D seeds 0–5 (Azure ML) running.
- **Infrastructure:** the A100's root disk filled at ≈ 18:30 (cleaned: venv to `/nvme`, cache and unused weights removed; 18 GB free); the A100 was evicted again ≈ 19:25.

**2026-12-31 16:55 IST — P1.1's θ₀ curvature complete; the directional predictor does not beat the trace; the probe so far supports a geometry effect.** (spend ≤ $29.01 of $60)
- **P1.1 (58 models, 220 runs; [PREDICTOR.md](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/phase16/PREDICTOR.md)):** pooled Spearman ρ of Δ `val_fwe` with P = ½ c(g_alg) ‖Δθ‖² 0.926 (log–log R² 0.797), with the trace-based ½ (trace/d) ‖Δθ‖² 0.938 (R² 0.804), with ‖Δθ‖² alone 0.909 (R² 0.775), with KL 0.49 (R² 0.23). The same ordering within SFT and within RL. **The pre-registered directional predictor adds nothing over the bulk trace.** B/C trace ratio 1.33–1.35 on all 6 seeds; c(g) B/C 0.64–1.90 (SFT), 0.77–2.11 (RL).
- **P1.4 (seeds 2–5 of 6; [PROBE16.md](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/phase16/PROBE16.md)):** applying the same update d to every base, ΔL(B + d) > ΔL(C + d) and > ΔL(D + d) on every seed for nearly every direction (B/C ≈ 1.1–3), and D tends to forget less than C (D/C ≈ 0.6–0.9). Seeds 0–1 still running; the PREREG reading is computed on all 6.
- **Part 3 running:** P3.1 A seeds 3–5 (VM T4s), P3.3 D seeds 0–5 (Azure ML, A36), P3.2 X1 (9 runs on six Colab lanes started by the human). Part 2 starts on the A100 after the last probe.
- **Infrastructure:** the laptop rebooted ≈ 14:20 (queue restarted 15:13; VM jobs unaffected); the A100 and one T4 were evicted meanwhile and resumed.

**2026-12-31 13:10 IST — P1.5 complete; KL fails as a forgetting law across on- and off-policy updates.** (spend ≤ $21.51 of $60)
- **P1.5 (all 58 models; [QUANT16.md](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/phase16/QUANT16.md)):** int4 Δ `val_fwe` (mean ± sd over 6 seeds) D +0.038 ± 0.004, A +0.046 ± 0.005, C +0.050 ± 0.004, B +0.062 ± 0.006; paired by seed B − C +0.012, B − D +0.025, C − D +0.012 nats, each 6/6 seeds (p < 0.001). Greedy pass@1 lost: B 0.152, A 0.082, C 0.060, D 0.042. Track S the same order (pass@1 lost B_S 0.93, C_S 0.88, D_S 0.66, A_S 0.08). Spearman with the θ₀ trace +0.87 (34 models). **Paper B's prediction was D ≈ C < B: B is the least robust, as predicted, but D is more robust than C, not equal.**
- **P1.3 (KL of the k = 4 finals):** `kl_exact` A at k = 4: 0.020, 0.036, 0.031 (k = 1: 0.017–0.024) while Δ `val_fwe` rose from 0.004–0.006 to 0.14–0.16; B at 3e-5 seed 2: KL 0.005 with Δ `val_fwe` 0.213. At similar KL, off-policy updates forget ~30× more: the KL-to-base law cannot hold across on- and off-policy (Paper A's prediction), within the measured runs ([OFFPOLICY.md](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/phase16/OFFPOLICY.md)).
- **P1.2:** k = 8 seeds 0–1 all healthy (R11): Δ `val_fwe` A 0.286 / 0.463, B 0.259 / 0.477 (‖Δθ‖ 22–30, beyond every SFT run). Sign test "B's rise with k exceeds A's": 6 of 8 (seed, k) pairs so far, one-sided p 0.145.
- **P1.1 (36 of 58 θ₀ models):** pooled over 164 runs, Spearman ρ with Δ `val_fwe`: P 0.93, trace-based 0.94, ‖Δθ‖² 0.92, KL 0.41. B/C trace ratio 1.33–1.35 on 4 seeds; c(g_SFT) B/C 0.64–1.38, c(g_RL) B/C 0.77–1.95 (noisy; many R10 flags).
- **Infrastructure:** A100 evicted 3 times today (07:23, 09:36 → back 10:45, 12:38 → back 12:46), work resumed each time; one T4 redeployed after coming back with a dead GPU.

**2026-12-31 10:06 IST — Part 1 at about half; the A100 is out of Spot capacity.** (spend ≤ $13.09 of $60)
- **P1.0 done:** all 43 SFT finals re-run with checkpoints kept and on the Hub.
- **P1.5 (29 of 58 models, partial):** int4 Δ `val_fwe` per arm so far — D +0.036, A +0.046, C +0.053, B +0.065 (n 2–4 per arm); Track S B_S loses 0.93 greedy pass@1 under int4, A_S 0.08 ([QUANT16.md](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/phase16/QUANT16.md)). Read at the end, not now.
- **P1.1 (18 of 58 θ₀ models, partial):** pooled over 123 runs, Spearman ρ of Δ `val_fwe` with P (directional curvature × move²) 0.91, with the trace-based ½·(trace/d)·‖Δθ‖² 0.92, with ‖Δθ‖² alone 0.90, with KL to the base model 0.32; B/C trace ratio 1.33–1.35, c(g_SFT) B/C 0.64–1.04 on seeds 0–2 ([PREDICTOR.md](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/phase16/PREDICTOR.md)). The c(g) pairs often differ by > 10 % even at batch 128 (flagged, as R10 says).
- **P1.2:** all six k = 2 runs healthy (R11); seed 2: A +0.0201, B +0.0311. k = 8 running.
- **A100:** evicted at 07:23 (restarted within a minute) and at 09:36 (no capacity since); the probe and Part 2 wait for it; measurement jobs that need only the public Hub moved to Azure ML.

**2026-12-31 07:34 IST — first Part 1 numbers.** (spend so far ≤ $6.36 of the $60 cap, [SPEND16.md](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/phase16/SPEND16.md))
- **P1.0:** 22 of 43 SFT finals re-run with checkpoints kept; they reproduce the originals (mean |Δ| over 19 pairs: pass@1 0.005, ‖Δθ‖ 0.037, Δ `val_fwe` 7.5e-5; [SFT_REPLICATES.md](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/phase16/SFT_REPLICATES.md)).
- **P1.1 (partial):** c(u) = uᵀHu at θ₀ along the realised update of all 128 existing finals: SFT median 2.2e-4, RL median 6.3e-4 — two orders below the initial-gradient curvature c(g) (0.04–0.1 on the first models), and cos(u, g) ≈ −0.05: the realised move is nearly orthogonal to the first gradient. θ₀ curvature of the 58 models is running (4 of 58 done).
- **P1.2 (partial):** k = 2 for A and B, seeds 0–1, all healthy by R11: Δ `val_fwe` A 0.0150/0.0196, B 0.0205/0.0267 (k = 1: 0.004–0.007; k = 4: 0.14–0.21). At the same ‖Δθ‖ a k = 2 RL run forgets 0.010–0.018 nats more than SFT of the same arm and seed ([OFFPOLICY.md](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/phase16/OFFPOLICY.md)).
- **P1.5 smoke:** int4 on n-s0-B raises `val_fwe` by 0.059 nats and drops greedy pass@1 0.865 → 0.643.
- **Engineering:** A100 without Spot capacity 04:44–05:12 and with a full disk; Part 1's θ₀ curvature and quantisation moved to Azure ML low-priority T4 lanes (amendment A35, JSON outputs only); OOM fixes (5 A100 slots, curvature micro-batch 1); several queue races fixed (none changed a result).

**2026-12-31 04:58 IST — Phase 1.6 started.**
- **Pre-registered before any GPU step:** R10 (Hutchinson trace to < 3 % relative stderr, 64–512 probes; directional curvature c(g) = gᵀHg/‖g‖² along the SFT and RL gradients at θ₀ on 32 held-out FineWeb-Edu sequences, two batches, doubled once if > 10 % apart), R11 (off-policy run health), R12 (1.7B smoke ladder), R13 (int4 quantisation protocol), R14 (lane priority). The predictor is fixed now: **P = ½ · c(g_alg) · ‖Δθ‖²**.
- **Found before running (shapes the design):** the W2 SFT finals of seeds 0–2 were never kept, so P1.0 re-runs 31 of them with checkpoints kept (as replicates of the originals) and adds D and A SFT on seeds 3–5 (12 new). No X1 run and no D run has its step-300 optimizer state, so Part 3 re-runs them from step 0 by Phase 1.5's A1/A4 precedent (flagged for your decision; they are last in the queue).
- **Tests:** `advantage_clip_min` (P1.2's negative-advantage control) reproduces the pre-change k = 4 logs byte for byte (golden from `e520d87`) and zeroes exactly the negative-advantage token losses; R10's trace follows the fixed-probe run and stops by its rule; the RL gradient equals a brute-force sum; int4 of an identity matrix is exact. 10-step GPU smoke of k = 4 with zeroed negatives on a T4: no skipped or non-finite step, `sync_err` 0.00019, pass@1 0.229 → 0.618.
- **Running:** P1.2 (k = 2, 8 and zeroed-negative k = 4 for A and B at RL LR 3e-5, 18 runs) on the four Azure T4s. The A100 (P1.0, P1.1, P1.3–P1.5, Part 2) has no Spot capacity in its zone (`OverconstrainedZonalAllocationRequest`); the queue retries every 5 min.
- **P2.1 (Hub record, no GPU):** `HuggingFaceTB/SmolLM2-nanotron-ckpt` (rev `1d4b538`) has both pre-decay checkpoints, public: **1.7B** at step 4,714,000 (decay starts at 4,716,000), batch 4 × 1 × 256 × 2,048 = 2,097,152 tokens, peak LR 5e-4; **360M** at step 2,080,000, batch 6 × 1 × 128 × 2,048 = 1,572,864 tokens, peak LR 3e-3 ([p21_hub_record.json](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/results/phase16/p2/p21_hub_record.json)).
- **Budget:** Part 1 estimate ≈ $21.5 of the $60 Azure cap; Phase 1.6 total estimate ≈ $55–62 (Part 3 starts on Azure only if it fits).

## Phase 1.5 (started 2026-12-29 00:20 IST): closing the reviewer's holes before a bigger model

*Status: `STATUS.md` (top section). Pre-registration: [configs/phase15/PREREG.md](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/configs/phase15/PREREG.md) (R1–R9 decision rules, gates G2–G6 verbatim, wave designs, amendments A1–A4, written before any Phase 1.5 GPU step). Decision log: `results/phase15/decisions.jsonl`.*

**What Phase 1.5 answers.** The external review of Phase 1 left eight open points: equivalence needs a margin and more seeds; the dose effect may be all headroom; 300 RL steps is short (the B − A gap was still closing); no forgetting or SFT contrast; tasks are in-distribution; A's RL LR was at the grid edge; no hardware or RL-seed replicate; Track S had one seed, B_S at the ceiling and no C_S. Phase 1.5 runs every one of those, with the rules that decide run length, LR and task difficulty fixed in advance.

**2026-12-30 19:35 IST — a review pack for an independent reviewer.** Everything needed to check the conclusion in one place: every generated table, 24 graphs, the pre-registration and amendments A1–A33 verbatim, all 36 decision-log entries, the code that computes each number, all 299 runs in one table, and a page listing where the conclusion could be wrong (15 items) with the checks not yet run.
- **Notion:** the sub-page "Phase 1.5 review pack" at the top of this page (start page plus 18 sub-pages).
- **Repo:** [docs/phase15/review/](https://github.com/DisturbedCrow/cooldown-rl-phase1/tree/master/docs/phase15/review) (built by [tools/build_review15.py](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/tools/build_review15.py)); graphs [analysis/phase15/review_figs.py](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/phase15/review_figs.py); all runs [results/phase15/review/runs.csv](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/results/phase15/review/runs.csv) ([analysis/phase15/run_table.py](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/phase15/run_table.py)).

**2026-12-30 18:44 IST — A33 is in: once the move is matched, B forgets more than C at every RL move size tried. All runs are done, the VMs are deallocated and every kept checkpoint is on the Hub.**
- **Small move (A33.1, 6 seeds):** the earlier "no difference" at RL LR 1e-5 (+0.0001) compared a C that moved further (‖Δθ‖ 1.98–2.10) with B (1.53–1.64). With C at 7e-6 the moves match (C 1.56–1.68): B − C Δ val_fwe +0.0005 ± 0.0003 nats, 6/6 seeds, one-sided p 0.002 ([ROBUST.md](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/phase15/ROBUST.md)).
- **Large move (A33.2, now 6 seeds):** at RL LR 1e-4 with C read at B's norm, +0.0123 ± 0.0113 nats, 5/6 seeds, p 0.023; without seed 1, where C gained no RL accuracy, +0.0158 ± 0.0084, 5/5, p 0.007. At matched LR 1e-4: +0.0099 ± 0.0111, 5/6, p 0.040. Noisy but the same direction.
- **Reading:** the verdict is unchanged (NO-GO by G3; A33 is exploratory and re-decides nothing). At matched move B's extra forgetting is +0.0005 at ‖Δθ‖ ≈ 1.6, +0.0030 at ≈ 4 (A32.2) and +0.0123 at ≈ 11: it grows with the size of the move, under RL as under SFT.
- **Checkpoints (W8):** with your yes to a short-lived read-only SAS, 39 RL runs (128 folders, 52.2 GB) were copied from the Azure ML store to the Hub with 0 failures, and the SAS file was deleted on the VM at 18:02 ([HUB.md](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/phase15/HUB.md)).
- **Done:** all five VMs deallocated at 18:42. Spend ≈ $81.29 of attributed GPU time for Phase 1.5 ([SPEND.md](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/phase15/SPEND.md)). The full report is [docs/PHASE15.md](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/docs/PHASE15.md).

**2026-12-30 16:05 IST — A32's checks are in: the RL result holds at a directly matched move; on a second model the direction holds but is small. A33 is running.**
- **RL at a directly matched move (A32.2, 6 seeds):** C at RL LR 2.6e-5, chosen so its weights move as far as B's at 3e-5 (norms B 3.68–4.04, C 3.79–4.10). B − C Δ val_fwe +0.0030 ± 0.0005 nats, 6/6 seeds, p < 0.001. This replaces the interpolated estimate (+0.0029) with a measurement ([ROBUST.md](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/phase15/ROBUST.md)).
- **Second model family (A32.1, SmolLM2-135M, one pretraining seed, 3 SFT seeds):** B_S − C_S at matched move: 1e-5 −0.0000 (no difference); 3e-5 +0.0004, 3/3, Holm p 0.005; 1e-4 +0.0004, 3/3, Holm p 0.132 (no difference shown). Same direction, about a tenth of the 81M model's size.
- **SFT at 2e-4 on 6 seeds (A32.3):** +0.0091 ± 0.0026, 6/6. Every one of the 24 seed × LR pairs is positive.
- **Noise (A32.5):** changing only the SFT data order moves the 1e-4 result by 0.0008 on average, about the size of the pretraining-seed spread (0.0007); all values stay positive. One run repeated on an A100 and a T4 gave identical numbers.
- **Probe on 6 seeds (A30/A32.4):** still "mixed" by its rule: all six ratios above 1 (1.19–2.80), two below the 1.5 cut, and the random-direction control is noisy ([PROBE.md](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/phase15/PROBE.md)).
- **Running (A33, pre-registered 15:41):** does the RL result hold at a smaller move (C at 7e-6 vs B at 1e-5, 6 seeds) and a larger one (RL LR 1e-4 on seeds 3–5, so 6 seeds)? Azure only: the A100 has no Spot capacity, Kaggle's weekly quota is used up and both Colab accounts are still at their usage limits. Expected ≈ 18:45; the report is rebuilt and the VMs deallocated automatically.

**2026-12-30 12:12 IST — every run except W7's Hessian measurement is done; dose mediation (36 points) and W7's replicates logged.**
- **Dose mediation, 6 doses × 6 seeds (A27; seed-stratified test, A29.4):** within a seed, dose predicts final pass@1 (ρ +0.72 at RL LR 3e-5, +0.96 at 1e-5). Given pre-RL pass@1: +0.05 (permutation p 0.78) at 3e-5 — fully mediated by where the model starts — and +0.38 (p 0.036) at 1e-5, a small residual ([MEDIATION.md](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/phase15/MEDIATION.md)).
- **W7 (Track S) with RL seeds 1–2:** at the 1,500 cap A_S − B_S -0.184 (same sign as Track N); C_S − B_S +0.008, D_S − B_S +0.001 (within noise; Track S's own RL-seed noise threshold ±0.0902) ([W7.md](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/phase15/W7.md)).
- **Left:** W7's Hessian measurement on the A100 (≈ 13:00); then the report is rebuilt from the logs and every VM is deallocated automatically.

**2026-12-30 10:24 IST — the robustness runs are in: NO-GO stands, but the cooled-down model does forget more per unit of fine-tuning move.**
- **SFT on 6 pretraining seeds (A28/A29, written before the data):** B − C Δ val_fwe at **matched update norm**: 3e-5 +0.0011 ± 0.0005 (6/6 seeds), Holm p 0.002; 1e-4 +0.0054 ± 0.0007 (6/6 seeds), Holm p < 0.001; 3e-4 +0.0176 ± 0.0050 (6/6 seeds), Holm p < 0.001 nats; 21/21 seed × LR pairs positive (2e-4 on seeds 0–2 too). At matched steps it holds at 1e-4 and 3e-4 but not at G3's 3e-5; at G3's matched accuracy it does not show — that statistic reads B after few steps ([ROBUST.md](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/phase15/ROBUST.md)).
- **RL (6 seeds):** B − C at matched RL LR 3e-5 +0.0022 ± 0.0010 (6/6 seeds) nats; at matched update norm +0.0029 ± 0.0007 (6/6 seeds); at RL LR 1e-5 +0.0001 ± 0.0004 (5/6 seeds) (no difference); at 1e-4 inconclusive (C's seed 1 RL failed to learn).
- **Same-direction probe (A30):** mixed (A30's reading, 3 seeds): R = ΔL(B + t·dC) / ΔL(C + t·dB) at t = 1: 1.28, 1.19, 1.93; t = 2: 1.30, 1.38, 1.82; random direction: 1.03, 0.73, -3.72.
- **Off-policy at matched RL LR (A31):** both A's and B's forgetting rise about 30-fold from k = 1 to k = 4; the thesis' prediction does not hold at matched LR (B's rise exceeds A's on 2 of 3 seeds).
- **Mediation, seed-stratified (A29.4; 31/30 of 36 points so far):** within a seed, dose predicts final pass@1 (ρ +0.71 at 3e-5, +0.96 at 1e-5), but not once pre-RL pass@1 is accounted for (ρ +0.06, p 0.78; +0.33, p 0.12): the dose effect runs through where the model starts.
- **Reading:** the NO-GO follows mechanically from the Decision. Its stated reason ("no excess forgetting") is replaced in the report by: at 81M the cooled-down model forgets more per unit of parameter movement, under SFT and RL; the effect is small next to its lower loss; G3's matched-accuracy statistic hid it. A reviewer guide lists every claim, its evidence and its weaknesses ([FOR_REVIEWERS.md](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/docs/phase15/FOR_REVIEWERS.md)); the full report is [docs/PHASE15.md](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/docs/PHASE15.md).
- **Still landing (Spot evictions):** the last A27 RL runs (≈ 11:00–11:30), two W7 RL-seed replicates (≈ 11:25–11:50), W7's measurement (≈ 12:00). The report is rebuilt from the logs when they land.

**2026-12-30 04:55 IST — a methods review changes the reading of the forgetting result; robustness runs on every GPU.**
- **Review (a second model, 04:20):** G3's matched-accuracy statistic favours the cooled-down model by construction (B starts near the target accuracy, so it is read after few SFT steps), and at the same SFT LR B moves less. Recomputed by a committed script ([analysis/phase15/ROBUST.md](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/phase15/ROBUST.md)) on seeds 0–2: **at matched update norm, B − C forgetting is positive on every seed at every SFT LR** — 3e-5 +0.0008 ± 0.0002 (3/3 seeds > 0), 1e-4 +0.0051 ± 0.0007 (3/3 seeds > 0), 3e-4 +0.0161 ± 0.0074 (3/3 seeds > 0) nats; RL at matched update norm (RL LR 3e-5) +0.0026 ± 0.0007 (3/3 seeds > 0).
- **What changes:** the NO-GO stands (the Decision is mechanical: G3 failed), but its stated reason "no excess forgetting" is not what the matched-move read shows. The report's wording was corrected (A29.5) and a reviewer guide added ([docs/phase15/FOR_REVIEWERS.md](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/docs/phase15/FOR_REVIEWERS.md)).
- **Pre-registered before the new data (A28–A30):** SFT B, C on seeds 3–5 at 3e-5, 1e-4, 3e-4 (18 runs) with a paired one-sided t-test + Holm at matched update norm; W1's measurement of seeds 3–5's RL finals at matched RL LR; RL B @ 1e-4 (seeds 0–2) against C @ 1e-4; SFT at 2e-4; a same-direction probe (B moved along C's RL update and vice versa); a seed-stratified mediation test.
- **A27:** W6's E arms for seeds 3–5 (your A4.4(b)) are pretraining on the A100; their RL (both LRs) and pass@64 follow as each branch lands.
- **Fleet:** A100 (pretraining, W1b, probe), 4 Azure T4 VMs, 6 Azure ML T4 nodes, 4 Kaggle T4s (one account), 2 Colab T4s (your account and Abhinav's). W7's Hessian measurement is paused to make room. Everything is planned to end by about 10:30, with the report rebuilt from the logs by 11:00.

**2026-12-30 02:09 IST — main results in: verdict NO-GO (G3); C and D equivalent to B on six seeds; RL forgets little.**
- **Verdict (the pre-registered Decision): NO-GO** for scaling the original question, because G3 failed: at matched accuracy the cooled-down model does not forget more under SFT than the constant-LR one. Full write-up, every number from a script: [docs/PHASE15.md](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/docs/PHASE15.md).
- **R5 (six pretraining seeds, ±0.02 margin): both equivalent.** C − B at step 1,500 +0.0083, 90% CI [−0.0014, +0.0181]; D − B at step 300 −0.0044, [−0.0134, +0.0047].
- **G2 FAIL by the rule, not in the anticipated direction.** Every arm forgets < 0.005 nats after RL (bound 0.02), but the arms differ by more than 2 × their tiny seed sd. B forgets least at its pick (RL LR 1e-5); at matched RL LR forgetting is mostly set by the LR (about 5.9× from 1e-5 to 3e-5).
- **W5:** off-policy updates (k = 4) raise A's forgetting about 30× and B's about 10×, so the thesis' prediction does not hold.
- **W7 (Track S, seed 0, at the 1,500 cap; R1 not saturated):** A_S 0.777, B_S 0.983, C_S 0.993, D_S 0.985 pass@1. The signs match Track N's (A_S − B_S much larger). RL-seed replicates end about 06:00–08:30.
- **Phase 2 design** written ([docs/PHASE2_DESIGN.md](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/docs/PHASE2_DESIGN.md)): it starts with a 360M pilot that re-tests G3 (about 70–110 A100-h); the full matrix is about 2,200–4,600 A100-h at Spot prices.
- **Still running:** W6 seed 5 pre-RL measurements (about 03:00), W7 measurements (A100) and W7 RL-seed replicates (Azure ML).

**2026-12-29 21:20 IST — W6 pretraining done (seeds 3–5); every GPU busy; last runs end about 01:10.**
- **W6:** seed 5 pretrained and exported (19:16); seed 4's D RL done. RL running: seed 4 B, C (end about 23:20) and seed 5 B, C (about 00:55, 01:10), all on Azure T4s; Kaggle notebooks sat in the queue and were withdrawn before starting (A23, A25).
- **W7 pre-RL pass@1 / pass@64 (main Track S config):** A_S 0.068 / 0.785, B_S 0.853 / 0.992, C_S 0.849 / 0.982, D_S 0.768 / 0.975. At the real batch, C_S starts almost level with B_S.
- **W7 RL (seed 0, Azure ML):** at about step 1,100 A_S 0.775; B_S 0.989 near step 1,500; C_S 0.981 and D_S 0.975 at about step 900.
- **W7 RL-seed replicates restored (A24, your answer):** RL seeds 1–2 for A_S and B_S, on spare Azure ML capacity (end about 05:30–09:00).
- **Mediation (Phase 1's 18 points):** at RL LR 1e-5 the dose effect (ρ +0.83) disappears given pre-RL pass@1 (partial ρ −0.05, p 0.85) but not given pass@64 (+0.59, p 0.01); at 3e-5 ρ +0.42 → −0.51 (p 0.04) given pass@1.
- **R5 (6-seed TOST):** script ready; 4 seeds in (no interim verdict, by the rule).
- **Incidents:** A100 evicted again at 18:33 and 20:45 (4 today), t4-04 at 19:15, t4-03 at 20:34; all resumed from checkpoints. W7's measurements now run one model per call, so an eviction loses at most one model. W1 rebalanced with a fourth A100 part (A25).

**2026-12-29 18:27 IST — gates G3, G4, G6 decided; W3c, W4, W5 done; W6 seed 3 and W7 SFT done; W6 seeds 4–5 and W7 RL running.**
- **G6 PASS (R7):** replicates agree. Hardware differences +0.001 / −0.003. RL-seed sd: A 0.0032, B 0.0028.
- **R3 (LR edge):** A, C and D keep RL LR 3e-5. 1e-4 is worse on the seed mean for all three (A 0.686 vs 0.776,
  C 0.632 vs 0.821, D 0.763 vs 0.842).
- **R8 (SFT LR):** A 1e-4 (3e-4 tried: 0.681 < 0.802); B, C and D 3e-5. All are interior picks.
- **G3 FAIL (08:47) → NO-GO for scaling the original question.** At matched in-distribution accuracy, the cooled-down
  model (B) forgets no more than the constant-LR model (C): B − C −0.0009 nats, sd 0.00015 (at matched steps
  +0.00003 ± 0.00035). The reading is "no excess forgetting", not "cooldown protects". An exploratory probe at SFT LR
  3e-4 gave B − C +0.020 ± 0.015 (< 2 sd), so the effect is not reproduced at 81M up to the largest ‖Δθ‖ reached (A18).
- **W3c (RL to saturation, 9 runs to 1,500 steps):** R1 saturated at the 1,500 cap. Finals: A 0.898 ± 0.016,
  B 0.915 ± 0.013, C 0.921 ± 0.018. R2: no entropy collapse (45 checks). **G4 PASS (12:21):** final pass@1 is explained
  by pre-RL pass@64 for every arm (fit slope 0.048: the arms converge), so the head-start reading stands.
- **W4 (OOD):** R4 discarded all 5 OOD kinds (no RL on OOD; G5 not evaluable at 81M). W4 SFT on gcd 2 + base 4:
  B − C forgetting −0.0002 ± 0.0025 (exploratory).
- **W5 (off-policy, k = 4, seeds 0–2):** A 0.807 / 0.823 / 0.749 and B 0.857 / 0.868 / 0.856 at step 300.
- **W6 (seeds 3–5 for the 6-seed TOST):** seed 3 complete. Pre-RL pass@64 B 0.99, D 0.98, C 0.90, A 0.72 (the pattern
  of seeds 0–2). RL at 1,500: B 0.894, C 0.920. Seed 4 RL started 18:19 on Azure T4s; seed 5 is pretraining.
- **W7 (Track S at SmolLM2's real batch):** s15-stable, B, C and the D merge are trained (C_S did not diverge at the
  1M-token batch). R4's harder Track S set failed its B_S ≤ 0.70 check, so W7 uses the main Track S config with RL
  seed 0 (A20, **needs your review**). SFT: B_S sweep 1e-5 0.976, 3e-5 0.977, 1e-4 0.969 → pick 3e-5. A_S at 3e-5:
  pass@1 0.067 → 0.875, val_mix +0.005 nats (B_S +0.001). RL for all four arms runs on Azure ML (end about 00:00).
- **Incidents:** two A100 evictions (14:05, 16:13), two t4-03 evictions, and a laptop reboot (18:07). All runs were
  recovered from checkpoints. Four queue and trainer bugs were found and fixed with tests (A21, A23).
- **End estimate:** about 00:30 for the last runs (W6 seed 5's B and C, W7 C_S and D_S), then the W8 analysis and write-up.

**2026-12-29 01:15 IST — W0 nearly green; first waves running on Azure** (all Spot: 4 × T4, 1 × A100 80 GB).
- **Running:** W3a (A at RL LR 1e-4, 3 seeds: is 3e-5 A's best?), W3b (two RL-seed and two hardware replicates), the W1 smoke (forgetting + pass@64 + KL on existing RL finals), the OOD leak scan.
- **Found:** no Phase 1 RL run kept its step-300 optimizer state, so the "run RL to saturation" wave (W3c) re-runs its 21 runs from step 0, straight to 1,500 steps (human's choice). 3 RL finals were lost with their Colab runtimes; the other 86 are being measured.
- **Human decisions (00:49):** checkpoint repo made public (it was full); C and D also get an LR-edge check at 1e-4; seeds 3–5 include the E arms (36-point dose mediation); a failed replicate gate means pooled CIs, not NO-GO; fleet stays at 1 A100 + 4 T4s.
- **Facts:** SmolLM2-135M's real batch is 1,048,576 tokens (8 × 64 × 2,048), 4× the 262k Phase 1 used for Track S — the first suspect for C_S's divergence (W7 re-trains B_S and C_S at that batch). OOD leak scan so far: 0 matches in the 987,073 pretraining task documents (regenerated and decoded from the actual shard).
- **Budget:** ≈ $1 spent; projection ≈ $84–90 against the $80 cap (needs the human, STATUS).

---

## Summary

Recent papers show that the learning-rate cooldown at the end of pretraining lowers loss but leaves a sharper model that does **worse after supervised fine-tuning**. Nobody has tested whether the same holds for **reinforcement learning** (GRPO with verifiable rewards). Phase 1 is a small, free-GPU pilot (a 50M-parameter model trained from scratch, plus SmolLM2-135M) that asks one question in both directions: is a model that skipped its cooldown easier or harder to improve with RL? The arms differ only in their LR schedule; the hypotheses and decision rules were fixed before any RL result.

**Where we are (2026-12-28 16:30 IST): Phase 1's runs are all done (Stages 0–4 and Track S, including its measurements). The full review dossier is [docs/REVIEW.md](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/docs/REVIEW.md).** Track N (81M model, 3 seeds): 81 RL runs, every one counted. **Pre-registered H2: no. After RL, the cooled-down model B is not below A, C or D.** B ends above A by 0.067 pass@1 (A − B 95% CI [−0.107, −0.028], negative on all 3 seeds), and level with C (−0.023, CI includes 0) and with the merge D (−0.002). More cooldown gives a better RL outcome (H6: at RL LR 1e-5, final pass@1 rises monotonically from C 0.779 to B 0.843). The RL gain tracks flatness, but headroom explains it better (ρ with pre-RL pass@1 = −0.98). KL = 1e-3 changes nothing. Track S (SmolLM2-135M, one seed): constant-LR C_S was unstable on both attempts; after RL, A_S − B_S = −0.083, the same sign as Track N, with B_S at the ceiling. Open for the human (STATUS.md): the GO/NO-GO reading, the exploratory Track S Cx/Dx, the full Hugging Face Hub, and the Azure VMs.

---

## Phase status at a glance

| Stage | What it is | Status |
| --- | --- | --- |
| 0. Harness and verification | Kaggle job pushing, polling, resume chains, throughput, vLLM | **Done** (2 small items measured during Stage 2) |
| 1. Data | Tokenized web/edu corpus + synthetic verifiable tasks, train/val/test splits | **Done** (1.225B + 0.62B tokens, 0 leaks) |
| 2. Stable phase | Track N: 3 seeds × 0.8B tokens at constant LR; Track S: SmolLM2-135M pre-decay checkpoint | **Done.** Track N: LR 2e-3, 3 seeds × 0.8B. Track S: 200-step re-warm of SmolLM2-135M pre-decay (A_S) |
| 3. Arms + G1 gate | Cooldown / constant / merge / cooldown-length arms, sharpness and solution-density measurements | **G1 PASSED** (3 seeds). **All 10 arms × 3 seeds done and measured.** Track S: B_S done; C_S unstable on 2 of 2 attempts; measurements of A_S, B_S (+ exploratory Cx, Dx) running |
| 4. RL (GRPO) | Same recipe on every arm, pre-registered RL-LR sweep | **Done.** Track N: 81 runs (LR sweep, wave 2, X1, KL); Track S: 8 runs. **H2: B is not below A, C or D** (`analysis/STAGE4.md`) |
| 5. SFT arms, SFT→RL | Replicate the published SFT finding at our scale | Not started |
| 6. Write-up | RESULTS.md, paper skeleton, GO / CONDITIONAL / NO-GO | Not started. The mechanical GO-rule reading is in `analysis/STAGE4.md`; the call is the human's |

---

## Running right now (2026-12-28 16:30 IST): nothing

| Job | Where | Status | Expected finish |
| --- | --- | --- | --- |
| **Track N RL** (wave 1 + wave 2 + X1 + KL: 81 runs) | Kaggle T4 (6 accounts), Colab T4, Azure Spot T4 | **Done 07:45.** Every run counted (step 300, ≤ 1% skipped). Results: `analysis/STAGE4.md` § Wave 2 | done |
| Track S RL (8 runs) | Azure Spot A100 (GRPO slots) | **Done 10:44.** A_S 0.209 → 0.899 (3e-5) / 0.873 (1e-5); B_S 0.948 → 0.973 / 0.982; exploratory Cx and Dx 0.974–0.981. Everything but A_S is at the ceiling | done |
| Track S measurements | Azure Spot A100 | **Done 16:15.** Hessian trace A_S 1,006, B_S 1,071 (+6%; Track N +33–35%), exploratory Cx 933, Dx 801 (the merge is the flattest, as in Track N); B_S's entropy 15× lower than A_S's; no loss barrier. `analysis/STAGE3_S.md` | done |

### The main result (pre-registered H2): after RL, the cooled-down model is *not* worse

| Paired by seed (final pass@1 after RL) | mean | 95% CI | seeds |
| --- | ---: | --- | --- |
| A (stable, no cooldown) − B (linear cooldown) | **−0.067** | [−0.107, −0.028] | −0.063, −0.054, −0.085 |
| C (constant LR) − B | −0.023 | [−0.070, +0.025] | −0.045, −0.012, −0.011 |
| D (merge of C) − B | −0.002 | [−0.032, +0.029] | −0.015, +0.000, +0.010 |

![Final pass@1 after RL](https://raw.githubusercontent.com/DisturbedCrow/cooldown-rl-phase1/master/analysis/fig/stage4_h2_final.png)

- **More cooldown → better RL outcome (H6).** At RL LR 1e-5, final pass@1 rises monotonically from C 0.779 to B 0.843 (ρ = +1.00).
- **The model without a cooldown gains more but ends lower.** A: Δ +0.56 from 0.21; B: Δ +0.12 from 0.72. The same holds on the harder X1 tasks, where B has room to grow: Δ_A − Δ_B = +0.26 on every seed, and B still ends higher.
- **The RL gain is mostly headroom:** ρ(Δ, pre-RL pass@1) = −0.98, stronger than any flatness measure (|ρ| 0.40–0.87).
- **KL = 1e-3 changes nothing.**

![Dose–response](https://raw.githubusercontent.com/DisturbedCrow/cooldown-rl-phase1/master/analysis/fig/stage4_dose.png)

Runpod balance: **$13.08** before pod M; **$11.49** at 18:27; **$10.06** at 19:50 (pod S attempt 2); **$6.64** at 21:45 with pod S still running (≈ $2.40 left to go, ≈ $4.20 expected at the end).

**What went wrong:**
- **Pod S attempt 1 failed at 18:39 IST (cost ≈ $0.35).**
  - **Symptom:** the re-warm refused to start: *"Parent checkpoint was trained with a different config: ['data_id']"*.
  - **Cause:** the converted SmolLM2 checkpoint still carried the old Track S data's id (49e67d…). The `Final answer:` rebuild changed it to 393e66….
  - **Fix:** the checkpoint is at step 0 (0 tokens), so re-stamping its data id is correct. The chain now does that for step-0 checkpoints only, logs it, and the CPU rehearsal now reproduces the case.
  - **Attempt 2** re-stamped the id and trains normally.
- **Chrome closed at ≈ 17:45 IST, and both Colab runtimes died with it.**
  - **Lost:** about 11 pass@k results finished after 16:15 that were never collected (≈ 1.5 h of free T4), and ≈ 20 min of seed-2 C's measurement.
  - **Restarted:** both jobs, at 18:30. The measurement job skips finished models; pass@k runs only the models not yet collected.
  - **Cost:** $0.
  - **From now on:** Colab results are collected about every hour.

### Consistency check: Colab (T4, micro-batch 2) vs pod M (4090, micro-batch 4), same model (seed-1 C)

The agreement rule was written before λ_max, entropy and ECE were seen ([analysis/measure_consistency.py](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/measure_consistency.py)). The trace and loss pairs were already seen at that point, and the rule says so.

| Quantity | Colab | Pod M | Difference | Allowed | Result |
| --- | --- | --- | --- | --- | --- |
| val_mix loss | 3.33820152 | 3.33820152 | −1.9e-9 | 1e-4 | agree |
| Hessian trace | 998.181 ± 5.19 | 998.193 ± 5.19 | +0.012 | 14.67 (2 combined s.e.) | agree |
| λ_max | 8.0688 | 8.0692 | +0.0004 (0.005%) | 1% | agree |
| task-token entropy | 0.0158251 | 0.0158251 | +1.7e-9 | 1e-4 | agree |
| ECE | 0.00114901 | 0.00114901 | +8.5e-10 | 1e-4 | agree |

So the Colab measurements are used as they are. File: [measure_consistency.json](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/results/stage3/measure_consistency.json).

**New measurements so far:**

| Model | Hessian trace | λ_max | Task-token entropy | Density, loss only (σ 1e-3 / 3e-3 / 1e-2) | Density, both conditions | Base task pass@1 (64 problems) | Where |
| --- | --- | --- | --- | --- | --- | --- | --- |
| seed-0 C | 1011.4 | 8.03 | 0.0126 | 1.0 / 1.0 / 1.0 | (not measured: old code) | — | Colab |
| seed-0 D (merge) | **893.2** | 7.70 | 0.0059 | 1.0 / 1.0 / 1.0 | 1.0 / 1.0 / 1.0 | 0.781 | pod M |
| seed-0 A (earlier pod) | 1018.0 | 8.20 | 0.020 | 1.0 / 1.0 / 1.0 | — | — | pod 4 |
| seed-0 B (earlier pod) | 1355.9 | 9.19 | 0.005 | 1.0 / 1.0 / 1.0 | — | — | pod 4 |

On seed 0, the merge D's trace is the lowest of all four models: 12% below A and 34% below B. Its entropy, however, is as low as B's. This is one seed; the other seeds follow.

### Track S data rebuilt with `Final answer:` (D4)

[Kaggle CPU kernel](https://www.kaggle.com/code/gvivek008/cooldown-phase1-s1-data-s-final), code `2de2fd3`, return code 0, 20 min.

| Check | Result |
| --- | --- |
| Shards byte-identical to the first Track S build | 10 of 12 (every web shard, train and val_mix) |
| Changed | the two task shards (marker only) |
| Task docs in the same token quotas | train 482,531 (was 493,065); val_mix 16,082 (was 16,434) |
| Leak check | 483,000 task questions in train, **0** outside the train split |
| Marker scan, rebuilt samples (20 per source) | `Final answer:` starts a line in 20/20 task samples and 0/60 web samples. `####` is in 0/20 task samples and in 3/20 FineMath samples (headings) |

Track N keeps `####`. The verifier reads the marker from each task config. Details: `analysis/STAGE1.md`.

**Correction:** I estimated 1.5–2 h per measured model on a T4; the first one took 76 min.

**Not covered:** the measurement job loads one model at a time, so its `--interp` flag computes nothing (interpolation needs a pair of models). Q3 stays open.

### First Colab measurement: seed-1 C (constant LR, no cooldown)

| Seed 1 | Hessian trace (val_mix) | λ_max | Density (σ 1e-3 / 3e-3 / 1e-2) | Task-token entropy (nats) | ECE |
| --- | --- | --- | --- | --- | --- |
| A (stable) | 997 | 7.34 | 1.0 / 1.0 / 1.0 | 0.022 | — |
| **C (constant)** | **998.2 ± 5.2** | **8.07** | 1.0 / 1.0 / 1.0 | **0.0158** | 0.0011 |
| B (cooldown) | 1345 | 9.72 | 1.0 / 1.0 / 1.0 | 0.005 | — |

C's trace is the same as A's (+0.1%), as on seeds 0 and 2. Its λ_max lies between A and B (+10% over A). Its entropy also lies between them (0.0158 vs A 0.022 and B 0.005). File: [measure.json](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/results/stage3/measure-colab/n-s1-C/measure.json).

### Pre-RL pass@k from Colab (12 of 30 models so far)

256 test problems per task, 64 samples each at T = 1.0, 256 new tokens. Unbiased pass@k estimator. Greedy = one sample at T = 0.

| Seed | Arm | mul 3 pass@1 | pass@8 | pass@64 | greedy | sort 8 pass@1 | pass@8 | pass@64 | greedy | file |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | A | 0.261 | 0.701 | 0.941 | 0.488 | 0.207 | 0.581 | 0.828 | 0.438 | [json](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/results/stage3/passk-colab/n-s0-A/calibration.json) |
| 0 | C | 0.330 | 0.726 | 0.922 | 0.543 | 0.412 | 0.710 | 0.863 | 0.531 | [json](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/results/stage3/passk-colab/n-s0-C/calibration.json) |
| 0 | E05 | 0.495 | 0.894 | 0.988 | 0.711 | 0.599 | 0.863 | 0.953 | 0.762 | [json](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/results/stage3/passk-colab/n-s0-E05/calibration.json) |
| 0 | E10 | 0.561 | 0.937 | 1.000 | 0.805 | 0.680 | 0.934 | 0.988 | 0.852 | [json](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/results/stage3/passk-colab/n-s0-E10/calibration.json) |
| 0 | D | 0.573 | 0.947 | 1.000 | 0.797 | 0.646 | 0.892 | 0.957 | 0.812 | [json](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/results/stage3/passk-colab/n-s0-D/calibration.json) |
| 0 | E25 | 0.596 | 0.940 | 0.992 | 0.805 | 0.707 | 0.926 | 0.977 | 0.867 | [json](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/results/stage3/passk-colab/n-s0-E25/calibration.json) |
| 0 | E50 | 0.622 | 0.945 | 1.000 | 0.797 | 0.730 | 0.941 | 0.984 | 0.879 | [json](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/results/stage3/passk-colab/n-s0-E50/calibration.json) |
| 0 | F | 0.631 | 0.959 | 1.000 | 0.809 | 0.683 | 0.937 | 0.992 | 0.840 | [json](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/results/stage3/passk-colab/n-s0-F/calibration.json) |
| 0 | B′ | 0.650 | 0.947 | 1.000 | 0.824 | 0.776 | 0.959 | 0.988 | 0.902 | [json](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/results/stage3/passk-colab/n-s0-Bp/calibration.json) |
| 0 | B | 0.651 | 0.951 | 1.000 | 0.844 | 0.772 | 0.950 | 0.984 | 0.887 | [json](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/results/stage3/passk-colab/n-s0-B/calibration.json) |
| 1 | A | 0.121 | 0.442 | 0.742 | 0.352 | 0.316 | 0.683 | 0.832 | 0.492 | [json](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/results/stage3/passk-colab/n-s1-A/calibration.json) |
| 1 | B | 0.660 | 0.969 | 1.000 | 0.863 | 0.871 | 0.970 | 0.996 | 0.938 | [json](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/results/stage3/passk-colab/n-s1-B/calibration.json) |

- **Seed 0, mul 3, pass@1, from lowest to highest:**
  - A 0.261 < C 0.330 < E05 0.495 < E10 0.561 < D 0.573 < E25 0.596 < E50 0.622 < F 0.631 < B′ 0.650 ≈ B 0.651.
  - This is the order of the validation-loss gain for every arm except the merge D. By loss, D (87% of B's gain) sits between E25 (76%) and E50 (89%). By pass@1 it sits between E10 and E25.
- **Seed 0, sort 8:** D (0.646) falls further, to between E05 (0.599) and E10 (0.680). F (0.683, 96.5% of the loss gain) also falls, to below E25 (0.707). So a weight merge buys less task accuracy than its loss suggests.
- **Same tokens, no cooldown (seed 0):** C reaches about half of B's pass@1.
  - mul 3: 0.330 vs 0.651.
  - sort 8: 0.412 vs 0.772.
- **Headroom (Q1):** B, B′, D, E10, E50 and F reach pass@64 = 1.000 on mul 3, while A reaches 0.941 and C 0.922. Pass@1 still has room on every arm.
- **Seed 1 A is much weaker than seed 0 A on mul 3:**
  - pass@1 0.121 vs 0.261.
  - pass@64 0.742 vs 0.941.
  - Seed-1 B is close to seed-0 B (0.660 vs 0.651). The spread across seeds for A is large, so RL comparisons must use all three seeds.

---

## Decisions (all answered 2026-12-27, round 2)

| # | Question | Decision | What was done |
| --- | --- | --- | --- |
| D1 | Solution density saturated at the pre-registered σ (max loss increase 0.0018 vs threshold 0.105; density 1.00 everywhere) | (a) add σ ∈ {0.03, 0.1, 0.3} by dated amendment and implement the task condition (≥ 90% of task pass@1 retained) | [MEASURE_AMENDMENTS.md](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/configs/stage3/MEASURE_AMENDMENTS.md). Runs on pod M |
| D2 | Money | $10 added (balance $13.08) | Pod M ≈ $5.80, pod S ≈ $3.50, reserve ≈ $3.78 |
| D3 | Off-the-shelf SmolLM2-135M RL | **Dropped**: no cell in band; Track S is the controlled version | Nothing deleted |
| D4 | Track S answer marker | `Final answer:` (Track N keeps `####`) | Marker per track in the generator and verifier. Track N configs unchanged byte for byte (test). Rebuild kernel pushed |
| Q1 | B starts near the ceiling | Report as is + headroom-normalised gain + **extension X1** | [EXTENSIONS_PREREG.md](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/configs/stage4/EXTENSIONS_PREREG.md), committed `996dd8a` before any step-300 eval. X1 tasks: mul 5 + sort 10 (no cell met both constraints, so the closest cells were taken) |
| Q2 | Repetition rate saturated by the task format | Report as pre-registered + the rate after the marker | `rl/metrics.py`, logged per step in new runs |
| Q3 | Interpolation never measured | Run it on pod M | 3 seeds × (A→B, C→B), 11 points |

---

## Extension X1: matched headroom (pre-registered 2026-12-27 16:25 IST, before any step-300 eval)

**Why:** the frozen tasks were calibrated on A, so B starts near the ceiling there (seed 0, mul 3: pass@1 0.651, pass@64 1.000). X1 asks whether A's RL advantage survives when B has room to improve.

**How the cells were chosen** (from seed-0 B's calibration CSV: 16 problems × 32 samples per cell):
- B's pass@1 must be in [0.10, 0.40] and its pass@32 in [0.60, 0.90].
- A's pass@8 must be ≥ 0.20, so A also has something to learn from.
- No cell met all three, so per kind I took the cell closest to all of them (summed distance outside the ranges).

| cell | B pass@1 | B pass@32 | A pass@8 | distance | chosen |
| --- | --- | --- | --- | --- | --- |
| mul 3 | 0.596 | 1.000 | 0.605 | 0.296 | |
| mul 4 | 0.475 | 1.000 | 0.504 | 0.175 | |
| mul 5 | 0.176 | 0.875 | 0.043 | 0.157 | **yes** |
| sort 7 | 0.674 | 0.938 | 0.671 | 0.312 | |
| sort 9 | 0.627 | 1.000 | 0.372 | 0.327 | |
| sort 10 | 0.609 | 0.938 | 0.389 | 0.247 | **yes** |

**Runs:** A, B, C × 3 seeds = 9 runs, each arm at its wave-1 LR pick (C at B's). The cells are checked first on Colab (256 problems × 64 samples). If B's pass@1 on a chosen cell comes out above 0.70, I stop and ask before running X1.

**Predictions, written before any result:**
- **If sharpness hurts RL (H1):** A's advantage persists. The mean over seeds of Δ_A − Δ_B is > 0, with all three seeds the same sign.
- **If the ceiling explains it:** the advantage vanishes (mean ≤ 0).
- Anything else is reported as mixed.

**Caveats:**
- A barely solves mul 5 (pass@8 0.043).
- About a third of sort-10 samples hit the 256-token limit.

**Also pre-registered** (CPU, free):
- Every comparison is paired by seed.
- The headroom-normalised gain is reported, labelled not pre-registered.
- The mixed-group fraction per step (prompts with any gradient).
- Repetition after the marker.
- pass@8, greedy and pass@64 before and after RL, so "sharpening vs new problems" can be read.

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

Two arms share each session (one per T4) and quota counts session time, so the 168 single-GPU hours are about 84 session-hours. With two accounts (60 session-hours a week), pretraining alone takes about 1.5 calendar weeks. **Decision:** keep the full pre-registered matrix. Apply the brief's cut order (cooldown-length arm E down to 3 lengths, then the 1-sqrt cooldown B′, then the min-LR arm F) only if the projected end date passes four weeks after Stage 3 starts. The fused AdamW + `torch.compile` profile then measured +28% (nano) and +37% (135M) on a T4 with identical loss, so every run now uses it.

---

## Phase 1 — Data (done)

Full write-up: [analysis/STAGE1.md](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/STAGE1.md).

### What was built

- **Track N** (from scratch): 1.225B tokens in 16 shards. Training stream: 1.11B FineWeb-Edu (`sample-10BT`) + 90M synthetic tasks (7.5%). Held out: 20M mixed validation + 5M pure FineWeb-Edu.
- **Track S** (SmolLM2-135M continuation): 620M tokens in 12 shards. Training stream: 360M FineWeb-Edu-dedup, 120M Cosmopedia-v2, 75M FineMath-4+, 45M synthetic tasks; 20M mixed validation.
- Every source is pinned to a Hugging Face revision, and the SmolLM2 tokenizer to a model revision.

![Data mix](https://raw.githubusercontent.com/DisturbedCrow/cooldown-rl-phase1/master/analysis/fig/stage1_mix.png)

### Checks

| Check | Result |
| --- | --- |
| Synthetic test questions in training | **0** of 988,000 (N) and 494,000 (S) training questions fall outside the train split |
| Web train vs validation | Held out by a hash of each document's text, so an exact duplicate is always on the same side |
| Determinism | The two Track N builds (different accounts, different commits) are **byte-identical**: all 16 shard hashes match |
| Build time (Kaggle CPU, no GPU quota) | 40 min (N), 37 min (N, second account), 21 min (S) |

![Tokenizer statistics](https://raw.githubusercontent.com/DisturbedCrow/cooldown-rl-phase1/master/analysis/fig/stage1_tokenizer.png)

Example training items (synthetic tasks):

```
Q: 5854 * 68
A: 5854*8=46832; 5854*60=351240; 0+46832=46832; 46832+351240=398072
#### 398072

Q: sort 50 77 77 59 1
A: take 1 -> 1; take 50 -> 1 50; take 59 -> 1 50 59; take 77 -> 1 50 59 77; take 77 -> 1 50 59 77 77
#### 1 50 59 77 77
```

### Sample inspection (20 documents per source)

FineWeb-Edu: 20/20 English informational prose, some boilerplate. Cosmopedia-v2: 20/20 synthetic textbook and story text. FineMath-4+: 20/20 math (forum Q&A, LaTeX, worked problems), 1 in Spanish. Synthetic tasks: 40/40 well formed.

**Risk found:** FineMath uses `####` as a markdown heading (3 of 20 samples), and `####` is also our answer marker. Track S could learn to write `####` before things that are not answers. This will be measured on the base model before any RL (open question 5).

**Hub scan (2026-12-27, first 20,000 documents per source, [kernel](https://www.kaggle.com/code/vivekgupta008/cooldown-phase1-s1-marker-scan)):** `####` starts a line in **0** FineWeb-Edu documents but in **16%** of FineMath-4+ documents (about 6 headings each). **Track N is unaffected** (it has no FineMath). **Track S is affected**: by the reviewers' rule it should switch to the rarest candidate, `Final answer:` (0.5 per 10,000 FineMath documents) or `>>>>` (1.0). The human chose to keep `####` before this scan existed, so it goes back to the human. Full counts: `analysis/STAGE1.md`.

---

## Phases 2–4 — Pretraining (Track N done), arms (done), RL (running)

### Compute plan: Track N moves to a rented GPU (Stage 0b, 2026-12-26)

**Decision (by Vivek):** Track N pretraining (LR sweep, 3 stable runs, all arms) moves from Kaggle T4s to one rented GPU type on Runpod, hard budget **$50** for all of Phase 1. Kaggle's free quota is kept for GRPO (Stage 4) and Track S. Every Track N run uses the same GPU model and the same micro-batch, accumulation and compile setting.

**How it was measured.** `train/benchmark_gpu.py` runs the real training loop (`train.pretrain`) on random tokens for every (micro-batch, variant) at a fixed 131,072 tokens per optimizer step, each configuration in its own process, and reports the median tokens/s over steps 11–30.

1. **CPU test** of the script (tiny model): passes, plus a unit test.
2. **Free GPU check on Colab (Tesla T4)** before paying anything: nano baseline **16,597 tok/s**, matching the earlier Kaggle T4 numbers (16.1–16.5k), so the script measures the same thing; compile **25,114 tok/s**; out-of-memory runs were recorded and larger sizes skipped; the summary and cost lines printed.
3. **Runpod RTX 4090** ($0.89/h on demand, PyTorch 2.8 image), using the prompt's `runpod/bench.sh` verbatim at commit `a7389f6`. Pod terminated afterwards.

![RTX 4090 throughput](https://raw.githubusercontent.com/DisturbedCrow/cooldown-rl-phase1/master/analysis/fig/stage0b_rtx4090.png)

| Shape | Best configuration on the 4090 | Tokens/s | vs Kaggle T4 | Track tokens | GPU-hours | Cost at $0.89/h |
| --- | --- | --- | --- | --- | --- | --- |
| nano_50m (Track N) | micro-batch 32 × accumulation 4, compile | **176,015** | 10.9× (16.1k) | 7.6B | **12.0** | **$10.67** |
| smollm2_135m (Track S) | micro-batch 16 × accumulation 8, compile | **85,184** | 11.6× (7.3k) | 1.0B | **3.3** | **$2.90** |

- **Compile** (fused AdamW + `torch.compile`) is 1.6–1.8× faster than baseline on the 4090 and also uses less memory, so larger micro-batches fit (nano mb 32 runs only with compile).
- **Repeatability:** a shorter preliminary pass on the same pod agreed within 0.4% on every best configuration.
- **What this changes:** Track N pretraining was ~84 session-hours on free Kaggle (about 1.5 calendar weeks). On one 4090 it is about 12 GPU-hours, and with one pod per seed (after the ~40-minute sweep) the pretraining wall-clock is about 5 hours.

**Spend so far: $0.41 of $50** (one 4090 pod, ~28 minutes; account balance $10.00 → $9.59). Raw results: [results/stage0/runpod-bench-rtx-4090.json](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/results/stage0/runpod-bench-rtx-4090.json), Colab check: [results/stage0/colab-t4-verify-benchmark.json](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/results/stage0/colab-t4-verify-benchmark.json).

**Deviations, stated plainly:**
- The benchmark script was added unchanged, then fixed in a separate commit (`f0a694b`): unchanged, it kept a ~1 GB checkpoint per configuration and would have filled the 20 GB pod disk partway through, and it kept trying larger micro-batches after one ran out of memory.
- A shortened 12-step pass ran first; the official numbers are the rerun with the prompt's exact script.
- The 2026 Runpod console shows one on-demand price per GPU and no Community/Secure choice. Prices are higher than the brief assumed: RTX 4090 $0.89/h, A100 80GB PCIe $2.09/h.

### Hardware decision

Full write-up with every benchmark row: [analysis/STAGE0B_RUNPOD.md](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/STAGE0B_RUNPOD.md).

![GPU-hours per track](https://raw.githubusercontent.com/DisturbedCrow/cooldown-rl-phase1/master/analysis/fig/stage0b_track_hours.png)

- **Track N → RTX 4090**, micro-batch 32 × accumulation 4, fused AdamW + `torch.compile`, for every run (sweep, stable, all arms). 712M tokens per dollar; peak memory 18.9 of 24 GB.
- **Track S → RTX 4090**, micro-batch 16 × accumulation 8, compile: $2.90 instead of ~23 T4-hours of free Kaggle quota, which is kept for GRPO (Kaggle's T4 × 2 queue also waited 2–4 hours per kernel on 2026-12-26).
- **Compile is taken:** +69% to +78% (nano) and +56% to +74% (135M) over baseline on the 4090, no errors, less memory.
- **A100 benchmark not run (recommend skipping it, $0.90):** under the brief's rule the A100 would need ≥ 413k tok/s (2.35× the 4090) to win on tokens per dollar, and the whole Track N takes only ~4.5–5 hours on 4090s, so no card can save the 6 hours the rule's exception needs.

### Pre-launch fixes (done, all CPU-tested)

| Fix | What changed | Test |
| --- | --- | --- |
| Sweep warmup and hardware | Warmup 1M → **8M tokens** (same as the stable run), 4090 settings, and a new stability clause: *no upward drift in the last 20% of the run*; dated amendment in [LR_SWEEP_PREREG.md](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/configs/stage2/LR_SWEEP_PREREG.md), written before any sweep run | `tests/test_stage2_specs.py` |
| Seed-0 resume | The seed-0 sweep run at the chosen LR continues straight into the seed-0 stable run (0.1B tokens saved) | `tests/test_track_n_specs.py` |
| Full-validation final eval | The last eval of every run reads **all** 20M (mix) and 5M (FineWeb-Edu) held-out tokens, so the G1 gate is decided on full numbers | `tests/test_pretrain.py` |
| Verifier hardening | Reads the **last** `####` field; the 0.1 format reward needs an integer or an integer list, so a FineMath-style `#### Explanation:` earns nothing | `tests/test_stage1.py` |
| Checkpoint transport | `train/hub_push.py` / `hub_pull.py` to a private Hugging Face repo (only changed files upload); a new pod pulls its last checkpoint and resumes | `tests/test_hub.py` |
| Chain runner | [train/runpod_chain.py](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/train/runpod_chain.py) runs a phase's jobs one after another on one GPU, resumes from 15-minute checkpoints, pushes to the Hub every 15 minutes; pod script [runpod/track_n.sh](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/runpod/track_n.sh) | `tests/test_track_n_specs.py` |
| Arm specs | Generated by [configs/make_track_n.py](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/configs/make_track_n.py): every arm differs from its stable run only in the schedule; C saves 20 snapshots (every 5% of T) for the merge arm D | B′, F and E schedules checked against `lr_at()` at 5 points each |
| LR rule as code | [analysis/lr_pick.py](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/lr_pick.py) applies the pre-registered rule mechanically to the four sweep runs | `tests/test_lr_pick.py` |

### Launch plan (written 2026-12-27 03:35 IST; what actually ran is in Appendix N7)

Full plan: [runpod/PLAN.md](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/runpod/PLAN.md). One RTX 4090 per pod, 30 GB container disk, no volume; tokens are Runpod secrets the human adds, never typed by the agent.

| # | Pod | Jobs | Tokens | GPU-h | Cost |
| --- | --- | --- | ---: | ---: | ---: |
| **1 (asked now)** | seed0-a | LR sweep (4 runs) → seed-0 stable → seed-0 arms B, C | 1.5B | 2.8 | **$2.50** |
| 2 (later) | seed1, seed2 | stable → arms B, C | 2 × 1.2B | 4.2 | $3.70 |
| 3 (later) | three seed pods | arms B′, F, E05, E10, E25, E50 | 3 × 1.2B | 6.3 | $5.60 |
| Track S (later) | one pod | SmolLM2 branches B, C | 1.0B | 3.6 | $3.20 |

Planned Phase 1 total **$15.41** ($19.17 with 25% contingency) of the $50 cap, including the $0.41 already spent. The balance is checked before every pod is created, and each pod is terminated when its chain ends.

### G1 gate: PASSED on three seeds (2026-12-27 10:00 IST)

Full write-up: [analysis/STAGE3.md](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/STAGE3.md).

![G1 across seeds](https://raw.githubusercontent.com/DisturbedCrow/cooldown-rl-phase1/master/analysis/fig/stage3_g1.png)

| Arm | seed 0 | seed 1 | seed 2 | mean ± seed std (val_mix, full) |
| --- | ---: | ---: | ---: | ---: |
| A stable (0.8B tokens) | 3.2679 | 3.2633 | 3.2719 | 3.2677 ± 0.0043 |
| **B linear decay to 0** | 3.0836 | 3.0782 | 3.0872 | **3.0830 ± 0.0045** |
| B′ 1-sqrt decay | 3.0798 | 3.0742 | 3.0834 | 3.0791 ± 0.0046 |
| F decay to 0.1× | 3.0892 | 3.0837 | 3.0927 | 3.0885 ± 0.0045 |
| C constant LR | 3.2375 | 3.2340 | 3.2413 | 3.2376 ± 0.0037 |
| D merge of C's 20 snapshots | 3.1035 | 3.0980 | 3.1072 | 3.1029 ± 0.0046 |

- **Rule** (pre-registered): B below C by ≥ 3× C's seed std (0.011) and below A. **Observed C − B: 0.1538, 0.1557,
  0.1541**, so the smallest gap is 42× the threshold's std. **PASS.**
- Decay *shape* barely matters here: 1-sqrt beats linear by 0.004 on every seed, and stopping at 0.1× costs 0.006.
- The merge D lands 0.020 above B on every seed. That is inside H5's "within 20% of the B–C gap".

### How long does the cooldown need to be? (three seeds)

![Dose-response](https://raw.githubusercontent.com/DisturbedCrow/cooldown-rl-phase1/master/analysis/fig/stage3_dose.png)

| Decay over the last… | 0% (C) | 5% (E05) | 10% (E10) | 25% (E25) | 50% (E50) | 100% (B) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| val_mix, mean ± seed std | 3.2376 ± 0.0037 | 3.1715 ± 0.0042 | 3.1491 ± 0.0044 | 3.1201 ± 0.0044 | 3.0998 ± 0.0045 | 3.0830 ± 0.0045 |
| share of B's gain (seed 0 / 1 / 2) | 0% | 42 / 43 / 43% | 57 / 58 / 57% | 76 / 76 / 76% | 89 / 89 / 89% | 100% |

- Decaying over only the last 5% of the branch (10M tokens, about 76 optimizer steps) buys 42% of the full
  cooldown's gain; half the branch buys 89%. Most of the drop comes early in the decay.
- **The three seeds agree to within one percentage point.** Each seed shifts every arm's loss by the same amount, so
  the shape of the curve is much more precise than any one loss.
- For Stage 4 this is a graded "cooldown dose": if skipping the cooldown helps RL (H1), RL gain should fall step by
  step from C through E05…E50 to B.

### Before RL: the cooldown arm is already better at the RL tasks

![Pre-RL pass@k](https://raw.githubusercontent.com/DisturbedCrow/cooldown-rl-phase1/master/analysis/fig/stage3_prerl_passk_seed0.png)

The pre-registered calibration on arm A picked **3-digit multiplication** and **sorting 8 items** (A's pass@1 0.23 /
0.26 is inside the 0.10–0.40 band). These are frozen for every RL run. On the same tasks, B starts at pass@1 0.60 /
0.78 and C at 0.35 / 0.43. So the RL question is about the *gain* each arm gets and where it ends, which is
how H2 was pre-registered.

### Before RL: sharpness and confidence (three seeds, partial)

![Pre-RL measurements](https://raw.githubusercontent.com/DisturbedCrow/cooldown-rl-phase1/master/analysis/fig/stage3_prerl_measures.png)

| Arm | Hessian trace, seed 0 / 1 / 2 | top eigenvalue λ_max | answer-token entropy (nats) | calibration error (ECE) |
| --- | --- | --- | --- | --- |
| A | 1018 / 997 / 980 | 8.20 / 7.34 / 6.85 | 0.020 / 0.022 / 0.025 | 0.0018 / 0.0011 / 0.0022 |
| B | **1356 / 1345 / 1300** | **9.19 / 9.72 / 7.93** | 0.005 / 0.005 / 0.008 | 0.0007 / 0.0007 / 0.0011 |
| C | 1011 / — / 974 | — | — | — |

Trace: 20 Hutchinson probes, standard error 3–7. λ_max: 20 power iterations. Both on the same 131k val_mix tokens
for every arm. Entropy and ECE: 2,000 held-out task solutions.

- **The cooldown makes the model sharper, on every seed**: trace +33 / +35 / +33% over A, λ_max +12 / +32 / +16%.
  C, trained just as long at the peak LR, is as flat as A (−0.6%). So the sharpening comes from lowering the LR, not
  from the extra tokens, as the literature predicts (arXiv:2604.13627).
- **The cooldown model is far more confident on the RL tasks' answer tokens**: entropy 3.3–4.5× lower than A. Less
  entropy means less diverse GRPO samples, which is one way a cooldown could make RL harder. Stage 4 will check this
  against measured sample diversity.

Two problems, both recorded:

- **Solution density is saturated.** At the pre-registered noise scales no perturbation raises the loss by more than
  0.002 nats, against a 0.105 threshold, so every arm reads 100% and the metric cannot separate them. Changing the
  noise scale changes a pre-registered rule, so it is left for the human to decide.
- **The measurement step was under-budgeted (my error).** I capped it at 3 minutes per model, but one model takes
  about 12. A and B are measured on every seed, C's trace on two; the other seven arms need ≈ 5 GPU-hours. All the
  weights are now on public Kaggle datasets, so the free T4s can do it.

### Pre-RL measurements of all 30 models (pod M + Colab, 2026-12-27 21:45 IST)

**Sources** ([`results/stage3/measures_all.json`](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/results/stage3/measures_all.json), `analysis/measures_table.py`):
- **Launch pods:** A, B, and C's trace.
- **Colab:** C's λ_max and entropy (micro-batch 2).
- **Pod M:** the other 21 models, at micro-batch 4.

**Consistency check: all five quantities agree** between Colab and pod M on seed-1 C (`measure_consistency.json`).

Values are listed as seed 0 / seed 1 / seed 2.

| arm | Hessian trace | λ_max | task-token entropy |
| --- | --- | --- | --- |
| A | 1018 / 997 / 980 | 8.20 / 7.34 / 6.85 | 0.0201 / 0.0223 / 0.0251 |
| C | 1011 / 998 / 974 | 8.03 / 8.07 / 6.94 | 0.0126 / 0.0158 / 0.0169 |
| E05 | 1035 / 1030 / 993 | 7.90 / 8.21 / 6.64 | 0.0090 / 0.0086 / 0.0103 |
| E10 | 1056 / 1053 / 1016 | 7.97 / 8.43 / 6.71 | 0.0070 / 0.0067 / 0.0096 |
| E25 | 1118 / 1113 / 1070 | 8.12 / 8.69 / 6.90 | 0.0061 / 0.0056 / 0.0076 |
| E50 | 1205 / 1199 / 1151 | 8.53 / 9.10 / 7.21 | 0.0056 / 0.0052 / 0.0079 |
| D | 893 / 885 / 865 | 7.70 / 7.45 / 6.59 | 0.0059 / 0.0053 / 0.0078 |
| F | 1362 / 1361 / 1314 | 9.22 / 9.73 / 8.23 | 0.0057 / 0.0053 / 0.0078 |
| B′ | 1395 / 1382 / 1336 | 9.48 / 9.87 / 8.33 | 0.0053 / 0.0049 / 0.0076 |
| B | 1356 / 1345 / 1300 | 9.19 / 9.72 / 7.93 | 0.0052 / 0.0050 / 0.0076 |

![All 30 models](https://raw.githubusercontent.com/DisturbedCrow/cooldown-rl-phase1/master/analysis/fig/stage3_measures_all.png)

- **Trace rises with cooldown length on every seed:** E05 < E10 < E25 < E50 < B. F and B′ are as sharp as B.
- **The merge D has the lowest trace of all 10 arms on every seed:** 893 / 885 / 865, against A's 1018 / 997 / 980. C is as flat as A.
- **Entropy:** every decayed arm, and D, sits at ≈ 0.005–0.010, against A's 0.020–0.025 and C's 0.013–0.017.

#### Solution density (D1 amendment)

At the pre-registered σ ∈ {1e-3, 3e-3, 1e-2}, density is **1.0 for every model, every σ and both conditions**. Task pass@1 never dropped below 90% of the clean value, so the pre-registered density carries no ranking information. As the amendment states in advance, H3 then uses trace, λ_max and entropy only.

At the wider σ (10 draws; **exploratory**; all three wider σ reported), shown as loss / task / both, each per seed:

| arm | σ 0.03 loss | task | both | σ 0.1 loss | task | both |
| --- | --- | --- | --- | --- | --- | --- |
| A | 1.0 / 1.0 / 1.0 | 0.9 / 0.9 / 0.6 | 0.9 / 0.9 / 0.6 | 0.6 / 0.7 / 0.8 | 0.0 / 0.1 / 0.1 | 0.0 / 0.0 / 0.1 |
| C | 1.0 / 1.0 / 1.0 | 1.0 / 0.9 / 0.9 | 1.0 / 0.9 / 0.9 | 0.6 / 0.7 / 0.8 | 0.3 / 0.2 / 0.0 | 0.2 / 0.2 / 0.0 |
| D | 1.0 / 1.0 / 1.0 | 1.0 / 1.0 / 1.0 | 1.0 / 1.0 / 1.0 | 0.9 / 0.8 / 0.9 | 0.9 / 0.9 / 0.9 | 0.8 / 0.7 / 0.8 |
| B | 1.0 / 1.0 / 1.0 | 1.0 / 1.0 / 1.0 | 1.0 / 1.0 / 1.0 | 0.4 / 0.4 / 0.4 | 0.1 / 0.4 / 0.2 | 0.1 / 0.2 / 0.0 |

At σ = 0.3, every model reads 0.0.

**At σ = 0.1:**
- **Loss condition alone:** A and C are more robust (0.6–0.8 of draws keep the loss) than B (0.4), consistent with B being sharper.
- **Task condition:** A is the most fragile (0.0–0.1). Its task accuracy is lower to begin with, and a 10% relative drop is easier to hit.
- **The merge D is the most robust on both** (0.7–0.9).

#### Interpolation (Q3, pod M)

Per seed, 11 points between the models, on the 8 × 16 × 1024 val_mix tokens:
- **No barrier on any path.** Every A→B and C→B path lies on or below its straight chord (barrier 0.0000 on all 6).
- **Minimum near α = 0.9.** The lowest loss sits about 0.002 nats below B itself (seed 0: 3.1794 for A→B and 3.1790 for C→B, against B's 3.1812).
- **Distances:** B is 31.0% of ‖θ_A‖ away from A, and 30.7% of ‖θ_C‖ away from C.

![Interpolation](https://raw.githubusercontent.com/DisturbedCrow/cooldown-rl-phase1/master/analysis/fig/stage3_interp.png)

### Stage 4 wave 1 done: the RL learning-rate sweep and the pre-registered pick (2026-12-27 21:30 IST)

All 18 runs ({3e-6, 1e-5, 3e-5} × A, B × seeds 0–2) reached step 300 with 0 skipped steps, so all count. Full table, every run, and the analysis: [analysis/STAGE4.md](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/STAGE4.md).

| arm | RL LR | seeds counted | eligible | mean pass@1 at step 300 | std over seeds | |
| --- | --- | --- | --- | --- | --- | --- |
| A | 3e-06 | [0, 1, 2] | yes | 0.6332 | 0.0288 |  |
| A | 1e-05 | [0, 1, 2] | yes | 0.7284 | 0.0289 |  |
| A | 3e-05 | [0, 1, 2] | yes | 0.7760 | 0.0302 | **pick** |
| B | 3e-06 | [0, 1, 2] | yes | 0.8155 | 0.0239 |  |
| B | 1e-05 | [0, 1, 2] | yes | 0.8433 | 0.0144 | **pick** |
| B | 3e-05 | [0, 1, 2] | yes | 0.8418 | 0.0216 |  |

**Picks: A → 3e-5, B → 1e-5.**
- **A's pick is the top of the grid**, so A's best RL LR may be higher.
- **B's 1e-5 vs 3e-5 is a 0.0015 near-tie.** The rule has no tie-break.
- **The picks differ**, so wave 2 runs the other 8 arms at both LRs: 48 runs.

**A vs B at their picks, paired by seed:**

| seed | A: pass@1 0 → 300 (Δ) | B: pass@1 0 → 300 (Δ) | ΔB − ΔA | pass@1(300) B − A | hn A / B |
| --- | --- | --- | --- | --- | --- |
| 0 | 0.229 → 0.786 (+0.558) | 0.712 → 0.849 (+0.137) | -0.420 | +0.063 | 0.723 / 0.477 |
| 1 | 0.216 → 0.800 (+0.584) | 0.765 → 0.854 (+0.089) | -0.495 | +0.054 | 0.745 / 0.379 |
| 2 | 0.192 → 0.742 (+0.550) | 0.696 → 0.827 (+0.131) | -0.418 | +0.085 | 0.680 / 0.431 |
| mean ± std | | | -0.444 ± 0.044 | +0.067 ± 0.016 | |

![A vs B paired by seed](https://raw.githubusercontent.com/DisturbedCrow/cooldown-rl-phase1/master/analysis/fig/stage4_ab_paired.png)

![Sweep curves, arm A](https://raw.githubusercontent.com/DisturbedCrow/cooldown-rl-phase1/master/analysis/fig/stage4_sweep_A.png)

![Sweep curves, arm B](https://raw.githubusercontent.com/DisturbedCrow/cooldown-rl-phase1/master/analysis/fig/stage4_sweep_B.png)

![Mixed-group fraction](https://raw.githubusercontent.com/DisturbedCrow/cooldown-rl-phase1/master/analysis/fig/stage4_mixed_groups.png)

**What the pre-registered rules license:** only the picks. H2 needs wave 2. No hypothesis is read from this sweep.

#### Exploratory (not a test of any hypothesis)

- **B starts high:** at step 0, B's pass@1 is 0.70–0.77 and A's 0.19–0.23.
  - At the picks, B's Δ is 0.42–0.50 smaller than A's on every seed.
  - B still ends higher on every seed: pass@1(300) B − A is +0.063 / +0.054 / +0.085 (seeds 0 / 1 / 2).
  - Headroom-normalised, A gains 0.68–0.75 of its headroom and B 0.38–0.48.
  - Headroom does not account for all of the gap, but this is one task config on which B starts near the ceiling. X1 (mul 5 + sort 10, cells chosen for B's headroom) is the pre-registered check.
- **The mixed-group fraction does not show the pattern the ceiling explanation predicted** ("B's much lower from step 0").
  - At step 1, B's is **higher**: 0.64 / 0.64 / 0.72, against A's 0.55 / 0.56 / 0.48 (seeds 0 / 1 / 2).
  - Over steps 1–10, B's is lower: 0.53–0.59, against A's 0.66–0.70.
  - Averaged over the whole run, it is 0.43–0.48 for B at 1e-5 and 0.49–0.51 for A at 3e-5.
  - Caveat: this definition counts the 0.1 format reward as a difference. The correctness-only fraction is logged from wave 2 on.
- **KL** at step 300 is 0.001–0.004 for B and 0.01–0.13 for A.
- **Step time:** 14.4–15.5 s per step on a T4 (vLLM), ≈ 90 min per 300-step run including 13 evals.

**X1 cell check** (seed 0, Colab, 256 problems × 64 samples per cell):

| | mul 5 pass@1 | pass@8 | pass@64 | sort 10 pass@1 | pass@8 | pass@64 |
| --- | --- | --- | --- | --- | --- | --- |
| B | 0.255 | 0.730 | 0.949 | 0.573 | 0.913 | 0.980 |
| A | 0.015 | 0.088 | 0.316 | 0.057 | 0.276 | 0.605 |

B's pass@1 is ≤ 0.70 on both cells, so X1 proceeds as pre-registered. A has little signal on mul 5, as the pre-registration warned.

### Stage 4 pilot passed; the RL learning-rate sweep is running (2026-12-27 12:50 IST)

The pilot ([kernel](https://www.kaggle.com/code/vivekgupta008/cooldown-phase1-s4-pilot-n-s0), logs in
`results/stage4/pilot-n-s0/`) ran GRPO with vLLM on two T4s: seed-0 A and B at RL LR 1e-5 for 15 minutes each.

![Stage 4 pilot](https://raw.githubusercontent.com/DisturbedCrow/cooldown-rl-phase1/master/analysis/fig/stage4_pilot.png)

| | steps in 15 min | s / step (generate + train) | eval pass@1, step 0 → 25 | greedy pass@1, step 0 → 25 | KL at the end |
| --- | ---: | ---: | ---: | ---: | ---: |
| A (no cooldown) | 49 | 14.8 (8.0 + 6.8) | 0.229 → **0.520** | 0.463 → 0.711 | 0.010 |
| B (cooldown) | 48 | 14.8 (7.9 + 6.9) | 0.712 → **0.788** | 0.865 → 0.900 | 0.001 |

- **The pipeline works end to end**: 0 skipped steps, the step-0 eval matches the calibration (A 0.23, B ≈ 0.7), and
  checkpoints resume. A full 300-step run takes about 85 minutes, so one 12-hour Kaggle session runs about 7 runs per
  T4, not 2.
- In 25 steps A gains 0.29 in pass@1 and B gains 0.08, but B starts near the ceiling. This is **not a result**: one LR,
  one seed, 25 of 300 steps. H2 is read on the final pass@1 and on Δ, over seeds, after the LR sweep.
- **The "best LR" rule was missing from the spec**, so it was fixed before any full run:
  [configs/stage4/RL_LR_PREREG.md](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/configs/stage4/RL_LR_PREREG.md).
  For each of A and B, the best RL LR is the one with the highest mean over seeds of pass@1 (T = 1.0) at step 300,
  among LRs whose three seeds all finish. The other arms then run at both picks.
- **Pushed 12:50 IST, waiting in the Kaggle GPU queue at 13:20 IST** (the pilot waited ≈ 65 min): all 18 sweep runs ({3e-6, 1e-5, 3e-5} × A, B × seeds 0–2), split across
  [sweep-w1a](https://www.kaggle.com/code/gvivek008/cooldown-phase1-s4-sweep-w1a) (gvivek008, 10 runs) and
  [sweep-w1b](https://www.kaggle.com/code/vivekgupta008/cooldown-phase1-s4-sweep-w1b) (vivekgupta008, 8 runs).
  `rl/pair_job.py` now runs a queue on each T4, never retrains a finished run, and keeps only the final weights of a
  finished run, so a dozen runs fit Kaggle's 20 GB output limit (tested).

### Seed-0 stable run and arms (finished 2026-12-27 06:39 IST)

Full write-ups: [analysis/STAGE2.md](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/STAGE2.md) (stable) and
[analysis/STAGE3.md](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/STAGE3.md) (arms).

![Seed-0 stable](https://raw.githubusercontent.com/DisturbedCrow/cooldown-rl-phase1/master/analysis/fig/stage2_stable_seed0.png)

The stable run resumed the 2e-3 sweep run (amendment 4) and trained to 0.8B tokens: 6,104 steps, **0 non-finite
steps**, stability clauses 1, 2 and 4 pass on the whole log, final full val_mix **3.268**.

![Seed-0 arms](https://raw.githubusercontent.com/DisturbedCrow/cooldown-rl-phase1/master/analysis/fig/stage3_arms_seed0.png)

| Arm | Schedule from 0.8B | val_mix (full, 20.0M tokens) | val_fwe (full, 5.0M tokens) |
| --- | --- | ---: | ---: |
| A | stable checkpoint (0.8B) | 3.268 | 3.501 |
| **B** | linear decay to 0 over 0.2B | **3.084** | **3.303** |
| C | constant 2e-3 to 1.0B | 3.237 | 3.468 |
| D | uniform merge of C's 20 snapshots | 3.103 | 3.324 |

**Cooldown gap B − C = −0.154 nats (−4.8%).** The merge D, with no extra training, lands 0.019 from B: 88% of the
gap, inside H5's "within 20% of the gap" (seed 0 only). **G1 is not decided on one seed**; seeds 1–2 give the seed std.

![Seed-0 merge](https://raw.githubusercontent.com/DisturbedCrow/cooldown-rl-phase1/master/analysis/fig/stage3_merge_seed0.png)

### Seeds 1 and 2: the same plots

Every number in these plots is in Appendix N2 (per run) and N2c (merge).

![Seed-1 stable](https://raw.githubusercontent.com/DisturbedCrow/cooldown-rl-phase1/master/analysis/fig/stage2_stable_seed1.png)

![Seed-2 stable](https://raw.githubusercontent.com/DisturbedCrow/cooldown-rl-phase1/master/analysis/fig/stage2_stable_seed2.png)

![Seed-1 arms](https://raw.githubusercontent.com/DisturbedCrow/cooldown-rl-phase1/master/analysis/fig/stage3_arms_seed1.png)

![Seed-2 arms](https://raw.githubusercontent.com/DisturbedCrow/cooldown-rl-phase1/master/analysis/fig/stage3_arms_seed2.png)

![Seed-1 merge](https://raw.githubusercontent.com/DisturbedCrow/cooldown-rl-phase1/master/analysis/fig/stage3_merge_seed1.png)

![Seed-2 merge](https://raw.githubusercontent.com/DisturbedCrow/cooldown-rl-phase1/master/analysis/fig/stage3_merge_seed2.png)

### GRPO step time (Stage 4 smoke, Colab and Kaggle T4s)

| Where | Backend | Generate s | Train s | Sync s | Step s | 300-step run (estimate) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Colab T4 | hf | 126.3 | 30.6 | 0.00 | 156.9 | 17.2 h |
| Colab T4 | **vllm** | 35.1 | 25.4 | 0.05 | **60.6** | **6.4 h** |
| Kaggle T4 | hf | 125.5 | 46.4 | 0.00 | 171.9 | 18.5 h |
| Kaggle T4 | **vllm** | 30.3 | 25.2 | 0.04 | **55.5** | **5.8 h** |

SmolLM2-135M, 64 prompts × 8 rollouts, ≤ 256 new tokens, fp16 ([results/stage4](https://github.com/DisturbedCrow/cooldown-rl-phase1/tree/master/results/stage4)).
vLLM's weight sync after every optimizer step works. **Stage 4 uses vLLM for every arm.**

### What went wrong (recorded as required)

- **Pods 2–4, first attempt:** all three 24 GB 4090s died at their first periodic eval with a CUDA out-of-memory error
  (the eval ran the full 32 × 1024-token batch, 6 GB of fp32 logits on top of ~19 GB of training memory; pod 1 had a
  48 GB card and was unaffected). Cost ≈ $1.00. Fixed by evaluating 8 rows at a time (identical values; tested), and
  the pod warm-up check now runs real-size evals, so this class of failure stops a pod in two minutes. The re-run
  pods passed their first evals.
- **Pod environment:** Runpod's raw environment editor silently drops variables unless "Update Variables" is pressed;
  the first pod needed one restart (nothing had run).
- **Colab GPU check found two real issues before any pod ran the affected code:** a test that relied on file
  permissions (Colab runs as root) and an optimizer flag that made a CPU-saved checkpoint fail to resume on CUDA (now
  set per device). Both fixed with tests.

### Track S starting checkpoint (verified)

The full conversion of SmolLM2's nanotron `135M/pre-decay` (step 1.6M, LR still at its 0.003 peak) passes every
check on 523,776 val_mix tokens: **pre-decay 2.474 vs released final 2.355** (difference 0.120 nats, z = 65: this is
the cooldown SmolLM2 itself went through), neighbouring stable point step-1440000 2.470, logits identical to the
reference, AdamW state carried over (182 groups, step 1.6M). Track S branches (re-warm → B, C → D) are coded and
checked on a Colab T4; they run if the balance allows after the Track N pods.

### Exploratory SmolLM2 RL: calibration finding

Off-the-shelf SmolLM2-135M (pre-decay, 3 solved examples in the prompt) almost never solves our synthetic tasks:
best cells pass@1 ≤ 4.7% (pass@32 up to 88% on 1-digit subtraction), anything with ≥ 3 digits 0%, and 52–93% of
samples run to the 256-token limit without an answer. No cell reaches the pre-registered band (pass@1 10–40% and
pass@32 60–90%), so this exploratory run needs a human decision. The Track N arms, which saw the task format in 7.5%
of their training data, are calibrated next on pod 4.

### LR sweep result (2026-12-27 04:26 IST)

Full write-up: [analysis/STAGE2.md](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/STAGE2.md). Applied on the pod by the
pre-registered rule the moment the four runs finished (code `analysis/lr_pick.py`, decision
[results/stage2/lr_pick.json](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/results/stage2/lr_pick.json)).

![LR sweep](https://raw.githubusercontent.com/DisturbedCrow/cooldown-rl-phase1/master/analysis/fig/stage2_sweep.png)

| Peak LR | Final full val_mix | 1 non-finite ≤ 1% | 2 no spike | 3 within 2% of best | 4 no drift | Stable |
| --- | ---: | --- | --- | --- | --- | --- |
| 1e-3 | 3.999 | pass (0.00%) | pass | pass (+1.1%) | pass | yes |
| **2e-3** | **3.954** | pass (0.00%) | pass | pass (best) | pass | **yes: the pick** |
| 4e-3 | 4.792 | pass (0.00%) | pass | **fail** (+21%) | pass | no |
| 1e-3, seed 1 (noise run) | 3.963 | | | | | seed noise 0.90% → tolerance stays 2% |

Every run: 100M tokens, 763 steps, **0 non-finite steps**, 167.7k–168.9k tokens/s on real data (benchmark 176k on
random tokens). 4e-3 trains without instability but plateaus 21% higher, so the rule's loss clause rejects it.

![Throughput](https://raw.githubusercontent.com/DisturbedCrow/cooldown-rl-phase1/master/analysis/fig/stage2_throughput.png)

### Complete Phase 1 (human decision 2026-12-27 04:15 IST, $10 added)

| Pod | What | Status | Est. cost |
| --- | --- | --- | ---: |
| 1 seed0-a | sweep → seed-0 stable → B, C → merge D | running | $2.70 |
| 2 seed1 | stable → B, C, D, B′, F, E05, E10, E25, E50 → measure every arm → export weights to Kaggle | starts when seed-0 stable passes 0.4B healthy | $4.40 |
| 3 seed2 | same for seed 2 | with pod 2 | $4.40 |
| 4 seed0-b | seed-0 B′, F, E05–E50 → measure all seed-0 arms → pass@k calibration → export | when seed-0 stable ends | $3.20 |
| Track S | SmolLM2-135M branches from the converted pre-decay checkpoint | after its conversion kernel, if the balance allows | $3.50 |

Code for pods 2–4 (`b0bfef4`) was **checked on a Colab T4 first**: training with fp16, fused AdamW and torch.compile,
branching, the merge, the measurement runner and the pass@k calibration all ran on CUDA; the CPU-to-GPU rehearsal of
the whole chain passed on the T4 ([runpod/PREFLIGHT.md](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/runpod/PREFLIGHT.md)).
Stage 4 in full is about 66 GRPO runs (≈ 200 T4-hours against 60 free per week, or ≈ $60 on a 4090), so RL runs on
free GPUs in the pre-registered order (calibration, then seed-0 A, B, C) and its remainder comes back with measured
prices.

**Track S starting checkpoint** (lane D.2, [tracks_s/README.md](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/tracks_s/README.md)):
SmolLM2's nanotron `135M/pre-decay` checkpoint (step 1,600,000 = 1.68T tokens, LR still at its 0.003 peak) converts
cleanly, optimizer state included (182 AdamW groups, β (0.9, 0.95), wd 0.01, Adam step 1.6M; fp32 master weights).
In the smoke check its loss is clearly above the final model's (2.673 vs 2.528 on 512 tokens; the full check uses
524k tokens) and its logits match the reference within 2e-5. The full conversion kernel is running on free Kaggle CPU.

### Launch 1: decisions, pre-flight, pod (2026-12-27)

**Decisions by the human** (launch-1 prompt): launch 1 GO; checkpoint repo **`vivek008g/cooldown-rl-phase1-ckpts`**
(private; the Hugging Face account is vivek008g); skip the A100 benchmark; approve the clause-3 amendment; keep the
`####` answer marker. Two dated amendments were written before any sweep run
([LR_SWEEP_PREREG.md](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/configs/stage2/LR_SWEEP_PREREG.md),
2026-12-27 01:10 IST): **clause 3** now measures each LR against the best of the runs that pass clauses 1, 2 and 4, so
an unstable run cannot set the bar; and a **pre-registered fallback**: if the seed-0 stable run fails a stability
clause, its arms are not started and the next-largest stable LR's sweep checkpoint is resumed instead, after the
human's yes.

**Pre-flight, all free, every row PASS** ([runpod/PREFLIGHT.md](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/runpod/PREFLIGHT.md), code pinned at `3d1089e`):

| Check | Result |
| --- | --- |
| Full CPU test suite | 104 tests, 0 failures, 0 skips |
| Config audit of all 31 Stage 2/3 jobs | every invariant holds (131,072 tokens/step, 8M warmup, schedules, 20 snapshots for C) |
| Whole launch-1 chain rehearsed on CPU | sweep → pick → stable → pod "dies" mid-run → new pod resumes from the Hub at the right step → B, C → merge D → full-val evals → figures render from the logs |
| Resume with a larger token budget | identical weights to one uninterrupted run |
| Pod start checks (GPU, disk, Hub write, Kaggle read, data hashes, eval sizes, ≥150k tok/s warm-up) | run in order, stop at the first failure (7 tests) |
| Hub push failures | retried in the background; three in a row stop the chain cleanly |

**Bugs the pre-flight caught** (each would have wasted the pod): (1) downloading the data notebook's outputs without a
version number returns the empty public quick-save (version 2), now pinned to version 1; (2) on the real Hub a
"folder does not exist yet" error arrives lazily, so every new job's first push would have failed (found by testing
against the real repo); (3) one Hub commit per file would hit the commit-rate limit, now one commit per push.

**Pod 1 (`seed0-a`)**: 1 × RTX 4090 (a 48 GB variant), $0.90/h with a 40 GB disk. On the pod, all seven start
checks passed: data sha256 OK in 179 s, eval sets exactly 20M and 5M tokens, **171,571 tokens/s** warm-up on real data.
The chain started 2026-12-27 03:33 IST. Progress is pushed to the private checkpoint repo every 15 minutes and watched
with [analysis/monitor.py](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/monitor.py).
Pod 2 (seed 1, ≈ $1.85) starts only when seed-0 stable has passed 0.4B tokens healthy.

**Built in parallel** (separate git worktrees, merged after review): `rl/` (Dr.-GRPO loop, pass@k calibration, monitor,
T4 smoke), `analysis/measure/` (Hessian trace, top eigenvalue, solution density, entropy/ECE, interpolation, spectra),
`analysis/monitor.py` and `analysis/fig_stage2.py` (live monitor and the Stage 2/3 figures).

### Execution order (pre-registered 2026-12-27, before any Stage 2 run)

Track N runs **seed 0 first**: the LR sweep, then the seed-0 stable run (which continues the seed-0 sweep run at the
chosen LR), then seed-0 arms **B** and **C** (and the merge D from C's snapshots), then the RL difficulty calibration and
**GRPO on seed-0 arms A, B and C**, all before seeds 1–2 and before arms B′, F and E. This is an execution order chosen
so the first RL signal arrives early; it does not change any hypothesis, arm definition, seed count or decision rule,
and every pre-registered run still happens. Launch plan and costs: [runpod/PLAN.md](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/runpod/PLAN.md).

### Learning-rate sweep (pre-registered before it runs)

The brief asks for the largest stable peak LR among 1e-3, 2e-3 and 4e-3, each trained on 100M tokens. Four runs: 1e-3, 2e-3 and 4e-3 with seed 0, plus 1e-3 with seed 1 to measure seed-to-seed noise. They now run on the Runpod RTX 4090 (compute plan above) instead of Kaggle. An LR counts as stable when at most 1% of steps are skipped for non-finite values, the training loss never exceeds 1.5× its running minimum after warmup, and its final validation loss is within 2% of the best. If the two 1e-3 seeds differ by more than 2%, the tolerance widens to 3× that difference. Rule: [configs/stage2/LR_SWEEP_PREREG.md](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/configs/stage2/LR_SWEEP_PREREG.md).

Each run takes about 10 minutes on the 4090 (100M tokens at 176k tok/s). The 10-step Kaggle smoke of the sweep spec passed on real data (10/10 steps, 0 non-finite). Warmup is now 8M tokens and a fourth clause (no upward drift) was added before any sweep run, by dated amendment.

### What was running then (2026-12-27 03:35 IST)

Runpod pod `seed0-a`: the LR sweep (four 100M-token runs, ~10 minutes each), then the pick, the seed-0 stable run and
arms B, C, D. On free Kaggle: `rl-smoke` (T4, the GRPO step-time table) and `s1-marker-scan` (CPU). All have since
finished; what runs now is in the Stage 4 section above.

### What was ready then

- **Branching** (`init_from`): an arm starts from the stable checkpoint with its weights, optimizer state, step and data position, and changes only the LR schedule. Any other config difference is refused (tested).
- **Arm schedules** from one function: constant (A/C), linear to zero (B), 1-sqrt (B′), late-start cooldowns (E), decay to 0.1× (F) (tested).
- **Snapshots** for the merge arm D: fp16 weights at fixed token marks during arm C (tested).
- **Validation loss** every N tokens on both validation sets, with the same batches for every arm (tested).
- **Two arms per session** (`train/run_pair.py`): one process per T4; finds data and parent checkpoints by name in the kernel inputs (tested).

All 12 CPU tests pass on Kaggle at commit `c60f941`.

---

## Reviewer answers (comments on the Notion page, 2026-12-26) and what was done

| # | Reviewer answer (summary) | Status |
| --- | --- | --- |
| Q1 | The LR rule is right; add 8M-token warmup (same as the stable run) and a no-upward-drift clause over the final 20% | **Done** — dated amendment in `LR_SWEEP_PREREG.md`, specs updated, `tests/test_stage2_specs.py` |
| Q2 | 25% cooldown is not too long (most of the gain is inside 10–20%); state in the write-up that E at 5% is a 10M-token decay, ~76 optimizer steps | Accepted; noted for the write-up |
| Q3 | Don't cut; run seed 0 first (stable → B, C → calibrate → GRPO on A/B/C) and move Track N pretraining to Runpod ($50); GRPO is ~150 single-T4 hours | **Done** — order pre-registered above; 4090 benchmarked and chosen |
| Q4 | Try the nanotron conversion of SmolLM2's pre-decay checkpoint for one day; if it isn't clean, use fresh AdamW with the 200-step re-warm and document it | Next for Track S (not started) |
| Q5 | Decide the answer marker now, while a data rebuild costs ~1 h of free CPU; harden the verifier either way; count line-initial `####` against 2–3 candidate markers and switch to the rarest if `####` is common | Verifier **done**; sample count done (3/20 FineMath, 0 elsewhere); 20,000-document Hub scan running; recommendation follows it |
| Q6 | Exploratory SmolLM2 RL approved as the Stage 4 dress rehearsal: step-1440000 vs final, 2–3 solved examples in the prompt, deliverables = working T4 GRPO loop, measured step time, plot labelled exploratory | Next (`rl/`, not started) |
| Code (a) | The final eval (164k tokens) is too small for G1; add a full-val pass at the end of every arm | **Done** — the last eval reads all 20M + 5M held-out tokens |
| Code (b) | Checkpoints must cross accounts/providers: public kernels or a private HF Hub repo | **Done** — `train/hub_push.py` / `hub_pull.py`; repo name needed |
| Code (c) | `rl/`, `sft/`, `paper/` and the Stage 3 measurement code (Hessian trace, λ_max, solution density, pass@k, interpolation, spectra) don't exist; ~2 weeks of CPU work that should overlap with pretraining | Planned to start now, in parallel with launch 1 |

### Still open

See "Decisions needed and open doubts" at the top of this page (D1–D4, Q1–Q3).

---

## Links and artifacts (everything a reviewer needs)

### Code and documents (GitHub, public)

| What | Link |
| --- | --- |
| Every number of Phase 1 (also the appendix below) | [docs/NUMBERS.md](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/docs/NUMBERS.md), generated by [analysis/all_numbers.py](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/all_numbers.py) |
| Repository | [github.com/DisturbedCrow/cooldown-rl-phase1](https://github.com/DisturbedCrow/cooldown-rl-phase1) |
| Pre-registration: hypotheses, arms, decision rules (frozen before any RL result) | [EXPERIMENT_SPEC.md](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/EXPERIMENT_SPEC.md) |
| Stage 1 analysis (counts, leak check, samples, tokenizer) | [analysis/STAGE1.md](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/STAGE1.md) |
| LR-sweep selection rule (pre-registered) | [configs/stage2/LR_SWEEP_PREREG.md](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/configs/stage2/LR_SWEEP_PREREG.md) |
| Stage 0b analysis and hardware decision | [analysis/STAGE0B_RUNPOD.md](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/STAGE0B_RUNPOD.md) |
| Runpod launch plan and pre-flight | [runpod/PREFLIGHT.md](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/runpod/PREFLIGHT.md), [runpod/PLAN.md](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/runpod/PLAN.md) |
| Runpod benchmark results (RTX 4090) | [results/stage0/runpod-bench-rtx-4090.json](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/results/stage0/runpod-bench-rtx-4090.json) |
| GPU benchmark script and pod runbook | [train/benchmark_gpu.py](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/train/benchmark_gpu.py), [runpod/](https://github.com/DisturbedCrow/cooldown-rl-phase1/tree/master/runpod) |
| Stage 0 report (measured vs estimated) | [STAGE0_REPORT.md](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/STAGE0_REPORT.md) |
| Live status (running kernels, blockers, quota) | [STATUS.md](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/STATUS.md) |
| This update as Markdown | [docs/UPDATES.md](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/docs/UPDATES.md) |
| Training loop (resume, branching, eval, snapshots) | [train/pretrain.py](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/train/pretrain.py) |
| Track N chain runner, Hub transport, LR rule | [train/runpod_chain.py](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/train/runpod_chain.py), [train/hub_store.py](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/train/hub_store.py), [analysis/lr_pick.py](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/lr_pick.py) |
| Stable and arm specs | [configs/stage2/](https://github.com/DisturbedCrow/cooldown-rl-phase1/tree/master/configs/stage2), [configs/stage3/](https://github.com/DisturbedCrow/cooldown-rl-phase1/tree/master/configs/stage3) |
| Two arms per session runner | [train/run_pair.py](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/train/run_pair.py) |
| Synthetic tasks and verifier | [tasks/gen.py](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/tasks/gen.py), [tasks/verify.py](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/tasks/verify.py) |
| Data builder | [data/build.py](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/data/build.py) |
| Kaggle harness | [kaggle_harness/](https://github.com/DisturbedCrow/cooldown-rl-phase1/tree/master/kaggle_harness) |
| CPU tests | [tests/](https://github.com/DisturbedCrow/cooldown-rl-phase1/tree/master/tests) |
| Figure script (regenerates every chart from logs) | [analysis/figures.py](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/figures.py) |
| Raw logs behind the figures | [results/](https://github.com/DisturbedCrow/cooldown-rl-phase1/tree/master/results) |
| Full commit history | [commits](https://github.com/DisturbedCrow/cooldown-rl-phase1/commits/master) |

### Kaggle runs (public notebooks; open "Logs" and "Output" on each)

Each notebook page shows its code, the exact commit it cloned, its log, and its output files. Version 2 of each finished notebook only changed its visibility to public; the results are in version 1.

| Stage | Notebook | Account | What it shows | Result |
| --- | --- | --- | --- | --- |
| 0 | [stage0-smoke-a](https://www.kaggle.com/code/vivekgupta008/cooldown-phase1-stage0-smoke-a) | vivekgupta008 | Hardware and pinned-clone smoke | 2 × T4 attached |
| 0 | [stage0-smoke-b](https://www.kaggle.com/code/gvivek008/cooldown-phase1-stage0-smoke-b) | gvivek008 | Same on the second account | 2 × T4 attached |
| 0 | [stage0-chain-a2](https://www.kaggle.com/code/vivekgupta008/cooldown-phase1-stage0-chain-a2) | vivekgupta008 | Toy 2-kernel chain via kernel inputs | Passed |
| 0 | [stage0-benchmark-b](https://www.kaggle.com/code/gvivek008/cooldown-phase1-stage0-benchmark-b) | gvivek008 | First throughput benchmark (small batch) | 10.7k / 5.2k tok/s |
| 0 | [stage0-profile-a](https://www.kaggle.com/code/vivekgupta008/cooldown-phase1-stage0-profile-a) | vivekgupta008 | Larger-batch profile | 16.4k / 7.25k tok/s |
| 0 | [stage0-profile-a2](https://www.kaggle.com/code/vivekgupta008/cooldown-phase1-stage0-profile-a2) | vivekgupta008 | Repeat profile | 15.7k / 7.4k tok/s |
| 0 | [stage0-vllm-b](https://www.kaggle.com/code/gvivek008/cooldown-phase1-stage0-vllm-b) | gvivek008 | First vLLM probe | Failed (PyTorch swapped mid-process) |
| 0 | [stage0-vllm-a](https://www.kaggle.com/code/vivekgupta008/cooldown-phase1-stage0-vllm-a) | vivekgupta008 | Second vLLM probe | Failed (same cause) |
| 0 | [stage0-vllm-a2](https://www.kaggle.com/code/vivekgupta008/cooldown-phase1-stage0-vllm-a2) | vivekgupta008 | vLLM in a fresh process | Works, 1,231 tok/s |
| 0 | [stage0-resume-a1](https://www.kaggle.com/code/vivekgupta008/cooldown-phase1-stage0-resume-a1) | vivekgupta008 | Real training segment 1 (steps 1–30) | ckpt.pt saved |
| 0 | [stage0-resume-a2](https://www.kaggle.com/code/vivekgupta008/cooldown-phase1-stage0-resume-a2) | vivekgupta008 | Segment 2 resumes from segment 1 | Steps 31–60, 0 non-finite |
| 1 | [s1-data-n-smoke](https://www.kaggle.com/code/vivekgupta008/cooldown-phase1-s1-data-n-smoke) | vivekgupta008 | Track N data smoke, first try | Failed (nvidia-smi on CPU; fixed) |
| 1 | [s1-data-n-smoke2](https://www.kaggle.com/code/vivekgupta008/cooldown-phase1-s1-data-n-smoke2) | vivekgupta008 | Track N data smoke | Passed, 0 leaks |
| 1 | [s1-data-s-smoke](https://www.kaggle.com/code/gvivek008/cooldown-phase1-s1-data-s-smoke) | gvivek008 | Track S data smoke, first try | Failed (same; fixed) |
| 1 | [s1-data-s-smoke2](https://www.kaggle.com/code/gvivek008/cooldown-phase1-s1-data-s-smoke2) | gvivek008 | Track S data smoke | Passed, 0 leaks |
| – | [cpu-tests-1](https://www.kaggle.com/code/vivekgupta008/cooldown-phase1-cpu-tests-1) | vivekgupta008 | All 12 unit tests on Kaggle | 12/12 pass |
| 1 | [s1-data-n](https://www.kaggle.com/code/vivekgupta008/cooldown-phase1-s1-data-n) | vivekgupta008 | Full Track N data build | 1.225B tokens, 0 leaks |
| 1 | [s1-data-n](https://www.kaggle.com/code/gvivek008/cooldown-phase1-s1-data-n) | gvivek008 | Same build on the second account | Byte-identical to the first |
| 1 | [s1-data-s](https://www.kaggle.com/code/gvivek008/cooldown-phase1-s1-data-s) | gvivek008 | Full Track S data build | 620M tokens, 0 leaks |
| 2 | [s2-sweep-smoke](https://www.kaggle.com/code/gvivek008/cooldown-phase1-s2-sweep-smoke) | gvivek008 | 10-step smoke of the LR sweep, both T4s, real data | Passed (10/10 steps, 0 non-finite) but data reads slow, fixed |
| 0 | [s0-profile-opts](https://www.kaggle.com/code/vivekgupta008/cooldown-phase1-s0-profile-opts) | vivekgupta008 | Fused AdamW / torch.compile / two-arm contention | compile +28% (nano) / +37% (135M), same loss |
| 1 | [s1-marker-scan](https://www.kaggle.com/code/vivekgupta008/cooldown-phase1-s1-marker-scan) | vivekgupta008 | Answer-marker counts in 20,000 Hub documents per source (CPU) | `####`: 0 in FineWeb-Edu, 16% of FineMath docs |
| 2 | [s2-convert-s](https://www.kaggle.com/code/vivekgupta008/cooldown-phase1-s2-convert-s) | vivekgupta008 | Track S: SmolLM2-135M pre-decay checkpoint conversion | Clean, optimizer state included |
| 4 | [rl-smoke](https://www.kaggle.com/code/vivekgupta008/cooldown-phase1-rl-smoke) | vivekgupta008 | GRPO step time on a T4, HF vs vLLM backends | vLLM ≈ 58 s/step |
| 4 | [s4-pilot-n-s0](https://www.kaggle.com/code/vivekgupta008/cooldown-phase1-s4-pilot-n-s0) | vivekgupta008 | GRPO pilot, seed-0 A and B, LR 1e-5, 15 min (v1 failed at install; v2 ran) | 14.8 s/step, 0 skipped |
| 4 | [s4-sweep-w1a](https://www.kaggle.com/code/gvivek008/cooldown-phase1-s4-sweep-w1a) | gvivek008 | RL-LR sweep: seed 0 (3 LRs) + seed 1 (2 LRs), A and B | Running since ≈ 13:55 IST; 2 of 10 runs finished (16:20 IST) |
| 4 | [s4-sweep-w1b](https://www.kaggle.com/code/vivekgupta008/cooldown-phase1-s4-sweep-w1b) | vivekgupta008 | RL-LR sweep: seed 1 (3e-5) + seed 2 (3 LRs), A and B | Running since ≈ 13:55 IST |
| 3 | Colab notebook [prerl_passk.ipynb](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/colab/prerl_passk.ipynb) | Colab (Chrome, Google account 2) | Pre-RL pass@k, 30 models | Running; 12 of 30 done (16:15 IST) |
| 3 | Colab notebook [prerl_measure.ipynb](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/colab/prerl_measure.ipynb) | Colab (Chrome, Google account 3) | Missing pre-RL measurements, 24 models | Running; 1 of 24 done (76 min per model) |

**Model weights (public Kaggle datasets, every arm, ≈ 225 MB each):** [seed 0](https://www.kaggle.com/datasets/vivekgupta008/cooldown-phase1-n-s0-weights) · [seed 1](https://www.kaggle.com/datasets/vivekgupta008/cooldown-phase1-n-s1-weights) · [seed 2](https://www.kaggle.com/datasets/vivekgupta008/cooldown-phase1-n-s2-weights): `n-s<k>-stable.pt` (A), `-B`, `-Bp`, `-C`, `-D`, `-E05`, `-E10`, `-E25`, `-E50`, `-F`.

Notebooks pushed from now on are public from the start. Earlier ones were made public after they finished (a quick save with no re-run), so the change could not disturb a live run. A later job still reads a public notebook's outputs as its input (tested).

## Log of updates

- **2026-12-28 16:30 IST** — **The Track S measurements are done** (A_S, B_S + exploratory Cx, Dx; Azure A100). B_S's Hessian trace is 6% above A_S's (Track N: +33–35%) and its λ_max 2% lower, but its task-token entropy is 15× lower. The merge Dx is the flattest (trace 801), as in Track N. No loss barrier. A fifth A100 eviction (14:41) and a laptop reboot (≈ 14:54) cost ≈ 20 min. The A100 is deallocated (not deleted). The review dossier (`docs/REVIEW.md`, also a Notion sub-page) collects all of Phase 1.
- **2026-12-28 13:30 IST** — The Track S measurement is not done yet (ETA ≈ 16:00). A fourth A100 Spot eviction (≈ 12:36) cut it after A_S and B_S were measured. Its script also had a 2-hour cap that would have cut it anyway (my error). The re-run measures one model at a time and keeps each finished model across evictions. Preliminary, from attempt 1: B_S's Hessian trace is 6% above A_S's (1,071 vs 1,006), against +33% in Track N. No loss barrier on the A_S→B_S or Cx→B_S paths. Also fixed: commit `4bd3190` had deleted three sections of `analysis/STAGE3_S.md` by mistake; they are restored, with the Cx/Dx RL rows.
- **2026-12-28 10:50 IST** — **All RL done** (Track N 81 runs; Track S 8 runs). The Track S measurement is still running (ETA ≈ 12:00–12:45). It was delayed by GPU contention and a third A100 Spot eviction. Decisions for the human: the GO rule reading, Cx/Dx, the Hub storage, and the VMs.
- **2026-12-28 07:55 IST** — **Track N RL complete** (Kaggle, Colab and Azure overnight). Pre-registered **H2: B is not below A, C or D after RL**. B beats A by 0.067 (CI excludes 0) and is level with D. More cooldown gives a better RL outcome. **Track S: C_S unstable on both attempts.** The re-run was stopped by the pre-registered stability clause at step 1,982. Exploratory C/D candidates were prepared for the human's decision. Night incidents: the Hub storage limit, 3 Spot evictions, and two resume bugs, fixed with tests.
- **2026-12-28 02:22 IST** — Plan for the 11:00 deadline. All remaining RL now runs from one queue on Azure: a free T4 or a GRPO slot on a Spot A100 takes the next run, and failures are re-run. The A100 replaces the 6 southeastasia T4s once they drain (about 02:45). It re-runs C_S, then hosts Track S RL. Kaggle has 12 kernels on all 6 accounts, all still queued. Colab has no GPU today on any account. Two runs were hit by Spot evictions; that is fixed, and they resume from checkpoints.
- **2026-12-28 01:32 IST** — **Track S: C_S diverged.** Pod S ended at 00:06 and terminated itself. Balance $4.50, ≈ $3.77 for this attempt. B_S trained cleanly: 2,108 steps, 0 non-finite, full val_mix 2.315. C_S (constant 3e-3) went to NaN at step 1,109 (≈ 291M tokens) and stayed NaN, so the merge D_S is NaN too. The measurement step ran out of GPU memory on A_S. Calibration finished for A_S and B_S. Files: `results/stage3/track-s/`. What to do with C_S is waiting on the human.
- **2026-12-28 00:42 IST** — The 25 wave-2 runs still queued on Kaggle moved to Azure, queued behind the current runs on the same 10 VMs: Kaggle is empty now. Added a Spot watchdog. An X1 run takes ≈ 130 min on a T4 against ≈ 72 min for a wave-2 run. Last VMs finish ≈ 07:30–08:45.
- **2026-12-28 ≈ 00:20 IST** (was stamped 00:45 by mistake) — Azure opened. 10 Spot T4 VMs (driver 580, the same vLLM/torch stack; 11.6 s per GRPO step) now run 35 RL runs, including all of X1 and KL. Wave 2 is spread over six Kaggle accounts, 25 of its runs still queued. The first 2 wave-2 runs are done on Colab.
- **2026-12-27 21:50 IST** — Pod M done: 21 models + consistency recheck + interpolation + density, 5.0 h, ≈ $4.54. All 30 models are now measured. Trace rises with cooldown length on every seed; the merge D is the flattest model on every seed. Pre-registered density is 1.0 everywhere; at σ = 0.1 D is the most robust. Interpolation paths have no barrier.
- **2026-12-27 21:45 IST** — Wave 1 done (18/18 runs counted). Pre-registered picks: A 3e-5 (top of the grid), B 1e-5 (0.0015 ahead of 3e-5). Wave 2 (48 runs) pushed: 24 on Kaggle (queued), 4 on Colab lanes (running). X1 cell check passed (B pass@1 0.255 / 0.573 ≤ 0.70). Pre-RL pass@k done for all 30 models.
- **2026-12-27 20:00 IST** — RL sweep part b done: 8 of 8 runs reached step 300 with 0 skipped steps. Pod S attempt 1 failed on a stale data id in the step-0 checkpoint (≈ $0.35); fixed, and attempt 2 is training. X1 cell check pushed to the idle Kaggle account.
- **2026-12-27 18:40 IST** — Pod S (Track S) started: pre-flight 7/7 PASS, warm-up 82,978 tok/s. Chrome closed at ≈ 17:45 and both Colab runtimes died; ≈ 11 uncollected pass@k results were lost and are being re-run (cost $0).
- **2026-12-27 17:35 IST** — Pod M's consistency check passed: Colab and pod agree on loss, trace, λ_max, entropy and ECE for the same model. Track S data rebuilt with `Final answer:` (leak check 0; only the task shards changed). Seed-0 D, the merge, measured: trace 893, the lowest of A, B, C, D on seed 0. The Colab measurement job was restarted in reverse list order.
- **2026-12-27 17:00 IST** — Round 2 started with the human's decisions on D1–D4 and Q1–Q3, and a $10 top-up. X1 and the analysis additions were pre-registered (`996dd8a`) before any step-300 eval. Pod M (Runpod 4090) started: missing measurements, interpolation, density with both conditions. Track S rebuild with `Final answer:` pushed to Kaggle CPU. The off-the-shelf SmolLM2 RL is dropped (no cell in band; Track S is the controlled version).
- **2026-12-27 16:20 IST** — New section: what is running right now. RL sweep: the first 2 of 18 runs finished (seed-0 A and B at LR 1e-5, 300 steps, 77 min each). Colab pass@k: 12 of 30 models done; seed-0 mul 3 pass@1 runs from A 0.261 to B 0.651, and C (no cooldown) reaches 0.330. Colab measurements: seed-1 C done in 76 min (trace 998, as flat as A; λ_max 8.07, between A and B).
- **2026-12-27 14:55 IST** — Two free Colab T4 jobs started (human's suggestion): pre-RL pass@k for all 30 models (first: seed-0 A mul 3 0.261 / sort 8 0.207) and the 24 skipped measurements. RL sweep running on both Kaggle accounts since ≈ 13:55 IST.
- **2026-12-27 13:20 IST** — Page expanded: decisions and doubts with their numbers (D1–D4, Q1–Q3); seed 1 and 2 figures; pre-RL measurement and pilot figures; Appendix with every number (generated from the committed logs by `analysis/all_numbers.py`).
- **2026-12-27 12:55 IST** — GRPO pilot passed (14.8 s/step on a T4; ≈ 85 min per 300-step run). RL-LR pick rule pre-registered. **All 18 RL-LR sweep runs launched** on both Kaggle accounts (lanes of 4–5 runs per T4).
- **2026-12-27 12:15 IST** — **Every Track N arm done on all three seeds**; all four pods finished and are gone (balance $3.08). Dose-response identical across seeds (5 / 10 / 25 / 50% of decay → 42 / 57 / 76 / 89% of B's gain). B sharper than A on every seed (trace +33–35%, λ_max +12–32%); C as flat as A. Weights of all 30 models public on Kaggle. Marker scan: `####` in 16% of FineMath docs, 0 in FineWeb-Edu. GRPO pilot still running.
- **2026-12-27 10:05 IST** — **G1 passed on three seeds** (C − B = 0.154 nats, 42× C's seed std). All arms done except E on seeds 1–2. Stage 4 task config frozen (mul 3 + sort 8); B starts RL far ahead (pass@1 0.60 vs 0.23). B is sharper (trace +33%). Solution density saturated; measurement step under-budgeted. GRPO pilot on Kaggle.
- **2026-12-27 06:45 IST** — Seed 0 complete: A 3.268, B 3.084, C 3.237, D 3.103 (full val_mix); cooldown gap 0.154 nats, merge recovers 88%. Pods 2–4 died on an eval OOM (24 GB cards), fixed, re-run, passing. GRPO step time measured on Colab and Kaggle T4s (vLLM ≈ 58 s/step). Track S checkpoint verified. SmolLM2 few-shot calibration: no cell in band.
- **2026-12-27 04:35 IST** — LR sweep done on pod 1: pick 2e-3 (all four runs 0 non-finite steps, 168k tok/s). Human added $10 and asked for the complete Phase 1: pods 2–4 for every arm of all three seeds, code checked on a Colab T4 first; Track S checkpoint converts cleanly; GRPO smoke running on Colab.
- **2026-12-27 03:35 IST (launch 1)** — Human approved launch 1 and closed all open questions; clause-3 amendment and stable-run fallback pre-registered; pre-flight all PASS (104 tests, rehearsal, audit; three bugs found and fixed); pod 1 started, 171.6k tok/s on real data; RL smoke pushed to Kaggle.
- **2026-12-27 (reviewer pass)** — Read the 7 reviewer comments on the Notion page; Q1, Q3 and code (a)/(b) were already implemented, Q2 accepted, Q4/Q6/code (c) scheduled, Q5 decision waiting on the Hub scan.
- **2026-12-27 (early)** — Hardware decided (RTX 4090 for both tracks, compile on); all pre-launch fixes done with 30 CPU tests passing (8M warmup amendment, full-val final eval, verifier hardening, Hub transport, chain runner, arm specs, LR rule as code); seed-0-first order pre-registered; launch plan written, launch 1 (≈ $2.50) waiting for approval.
- **2026-12-26 (night)** — Track N moves to Runpod (decision by Vivek, $50 cap). Benchmark script verified on a free Colab T4, then run on an RTX 4090: nano 176k tok/s, 135M 85k tok/s; Track N ≈ $10.67, Track S ≈ $2.90; pod terminated, $0.41 spent. Kaggle sweep smoke and compile profile done. A100 benchmark awaiting approval.
- **2026-12-26 (evening)** — Stage 1 done: full builds on both accounts, byte-identical Track N, 0 leaks, STAGE1.md with figures; all finished Kaggle runs made public; LR-sweep rule pre-registered; Stage 2 GPU smoke launched.
- **2026-12-26** — Stage 0 closed (vLLM and the real resume chain verified); Stage 1 code merged and tested; full data builds launched on both accounts; figures added.
- **2026-12-21/22** — Harness built; T4 hardware, quota, throughput and the toy chain measured.
