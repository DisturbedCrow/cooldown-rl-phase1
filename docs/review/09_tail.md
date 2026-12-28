## 8. Pre-registrations and amendments (dated; each file says what had been seen first)

| When (IST) | File | What |
| --- | --- | --- |
| 2026-12-21 | `EXPERIMENT_SPEC.md` §§ 0–13 | Question, arms, recipe, hypotheses H1–H6, decision rule |
| 2026-12-26 | `configs/stage2/LR_SWEEP_PREREG.md` | Peak-LR pick rule. Amendments 22:30 (fused AdamW + compile), 12-27 00:20 (8M warmup, 4090, clause 4, resume into stable) and 01:10 (clause 3 reworded, fallback); all before any sweep run |
| 2026-12-27 12:45 | `configs/stage4/RL_LR_PREREG.md` | RL-LR grid, pick rule, counting rule; written before any 300-step run |
| 2026-12-27 16:25 | `configs/stage4/EXTENSIONS_PREREG.md` | X1 (matched headroom), paired-by-seed reporting, headroom-normalised gain, mixed-group fraction, repetition after the marker, pass@8/greedy/pass@64; before any step-300 eval |
| 2026-12-27 16:35 | `configs/stage3/MEASURE_AMENDMENTS.md` | Density: task condition implemented, wider σ (after seeing saturation; says so). Interpolation run on pod M |
| 2026-12-27 | `EXPERIMENT_SPEC.md` § 14 | Addenda D1 (density), D3 (off-the-shelf SmolLM2 RL dropped), D4 (Track S marker), Q1 (X1) |
| 2026-12-28 01:52 | `configs/stage4/RL_LR_PREREG.md` | Hardware amendment: RL on T4 or A100 slots, fp16 on both, GPU recorded per run |
| 2026-12-28 01:52 | `configs/stage3/TRACK_S_C_RERUN.md` | The C_S re-run and how it is read. Result + exploratory Cx/Dx plan added 07:42, before their numbers |
| (in `analysis/stage4_wave2.py`) | docstring | "2 seed-std" fixed as \|mean paired diff\| / pooled seed sd (and / sd of differences), before any wave-2 number was read |

## 9. Incidents, failures and re-runs (all kept in the record)

- **Launch pods 2–4 (2026-12-27):** CUDA OOM in the eval on 24 GB cards. ≈ $1.00. Fixed by chunked evals (identical values, tested) and re-run.
- **Stage 3 measurement under-budgeted (agent error):** a 3-minute cap per model, when one takes ≈ 12 min. Completed later by pod M + Colab, consistency-checked.
- **Chrome closed at 17:45 on 12-27:** both Colab runtimes died. ≈ 1.5 h of free T4 was lost; restarted with skip-if-done.
- **Pod S attempt 1:** the resume guard refused the converted checkpoint (`data_id` changed by the D4 rebuild). $0.35. Fixed by a step-0-only re-stamp (tested).
- **Pod S attempt 2:**
  - C_S diverged (NaN from step 1,109), so D_S was NaN.
  - The measurement OOMed (another process held 5 GB).
  - Calibration of C_S was cut by the time cap.
- **Kaggle T4 queue backed up from ≈ 21:30 on 12-27.** Queued kernels that never started were deleted with no outputs. All remaining RL moved to Azure Spot (human decision), with Kaggle q-lanes as overflow (rounds 2–3 ran 33 runs).
- **Spot evictions** (centralindia T4s ≈ 01:46 and 04:10; the A100 at ≈ 05:50, 08:05, 10:17, 12:36 and 14:41). Four resume bugs were found and fixed with tests:
  1. a log line cut by the kill;
  2. 0-byte checkpoint files after a power cut (resume now skips them; saves fsync);
  3. evicted jobs restarted in another slot's folder (now sticky);
  4. evictions consumed retry attempts.
  - Every counted run has 300 unique steps and ≤ 3 skipped.
  - `rl-s-Dx-lr3e-5/segment.json` was rebuilt from the run's own step-300 state after a power cut emptied it, and is marked `"reconstructed"`.
- **HF Hub private storage full (12-28 04:38).** Checkpoint pushes stopped. Final RL weights of runs that finished after that point are on the Azure VM disks (deallocated, not deleted) and in Kaggle outputs, not on the Hub. Needs a human decision.
- **Track S measurement (12-28):**
  - A 2-hour `timeout` in the script (agent error) plus the 12:36 eviction. Re-run one model at a time, each kept across evictions.
  - The 14:41 eviction came 5 min after B_S finished. The laptop running the watchers rebooted at ≈ 14:54 (its scratchpad and watchers were lost; they now live in the git-ignored `runs/watch/`), so the A100 was restarted by hand at 14:57.
  - Finished 16:15; committed `79a7419`.
- **Records fixed while compiling this dossier:**
  - Commit `4bd3190` had deleted three sections of `analysis/STAGE3_S.md`; restored in `e19356a`.
  - `run_gpu.json` lacked the Cx/Dx Track S runs, so they showed as "Azure T4"; all 8 Track S runs were on the A100.
  - Two forward-dated timestamps were corrected earlier.
- **Colab** had no GPU on any account on 12-28 (usage limits).

## 10. Compute and cost

| Resource | Used for | Cost |
| --- | --- | --- |
| Runpod RTX 4090 | Benchmark $0.44; failed first launch ≈ $1.00; Track N pods seed0-a ≈ $3.0, seed1 ≈ $4.8, seed2 ≈ $4.7, seed0-b ≈ $3.1; pod M (measurements) ≈ $4.54; pod S ≈ $0.35 + ≈ $3.77 | **≈ $25.7 in total** (estimates from rate × time; they match the balance changes). Balance $4.50 |
| Azure (sponsored subscription; Spot) | 10 T4s (NC4as_T4_v3) and 1 A100 80 GB (NC24ads_A100_v4); RL waves 2/X1/KL, C_S re-run, Track S RL and measurements | Paid from sponsorship credits, not metered here; **≈ $15–20 at Spot rates (rough estimate, not a bill)**. 6 T4s deleted (human yes); 4 T4s and the A100 deallocated, not deleted (A100 at 16:20 on 12-28) |
| Kaggle (6 accounts, free T4) | Stage 0–1, data builds, RL wave 1 (18 runs), wave-2 q-lanes (33 runs) | $0 |
| Colab (free T4) | pre-RL pass@k (30 models), measurements (C), 3 RL runs, X1 check | $0 |

## 11. Caveats and threats to validity

1. **Tokens:** A has 0.8B tokens and B 1.0B, so A − B mixes the schedule with 0.2B extra tokens. The equal-token pair is C − B: −0.023, CI [−0.070, +0.025], 1.35 seed-sd.
2. **Headroom:** on the frozen tasks, B starts at pass@1 0.72 against A's 0.21, so Δ is dominated by starting skill (ρ = −0.98). X1 gives B headroom (0.45 at step 0), but A barely solves mul 5 (pass@8 0.04 before RL). Track S's B_S starts at 0.948.
3. **The RL horizon is short (300 steps).** Neither arm has plateaued: from step 200 to 300, A @ 3e-5 gains +0.027 and B @ 1e-5 +0.009 (§ 6C). A longer run could narrow the gap. That is an extrapolation, not a result.
4. **RL LR:** A's pick (3e-5) is the top of the grid, so its best LR may be higher. B's 1e-5 and 3e-5 tie (0.8433 vs 0.8418).
5. **Statistics:** n = 3 seeds (Track N), n = 1 (Track S). The t-intervals are wide; "2 seed-std" is not defined in the spec, so it is computed two ways.
6. **Scale and task family:** 81M and 135M parameters; synthetic arithmetic/sorting with a fixed scratchpad that the pretraining data contains (7.5% of Track N tokens). The repetition metric is saturated by the scratchpad format (≈ 0.96 for every arm).
7. **The mini-cooldown** (0.2B tokens, 20% of training) is not a production release cooldown. Track S's batch (262k tokens) is smaller than SmolLM2's (≈ 1M).
8. **Track S has no equal-token control** (C_S unstable on 2 of 2 attempts at constant 3e-3). Exploratory Cx/Dx saw ≈ 100M fewer tokens than B_S.
9. **Solution density is saturated** at the pre-registered σ. Wider-σ density is exploratory.
10. **Hardware mix:** all Track N RL ran on T4s (Kaggle, Colab, Azure), fp16. Same-GPU-type restrictions are reported and do not change H2.
11. **SFT (H1) has not been run**, so whether "cooldown hurts SFT" replicates at this scale is unknown. The spec reads the RL result against it.

## 12. Open decisions (the human's) and options for the next step

**Decisions pending:**
1. **GO / CONDITIONAL / NO-GO** (§ 6, "decision rule"; mechanically met by A–B only, with the caveats above).
2. **Track S Cx/Dx:** adopt them as C_S/D_S with a dated amendment, or record Track S as A_S/B_S only.
3. **HF Hub storage is full:** free space (for example s-C's NaN weights), make the checkpoint repo public, or upgrade.
4. **Azure VMs:** keep or delete the 4 deallocated T4s and the deallocated A100 (all disks kept; nothing runs).

**Options, with what each would resolve.** These are not recommendations. Costs are estimates.

| Option | Resolves | Rough cost |
| --- | --- | --- |
| Stage 5 as specified: SFT of A/B/C/D (3 SFT LRs × 3 seeds) + SFT → GRPO on A and B | H1, and whether the RL result contrasts with SFT at this scale (the paper's framing) | Mostly free T4 time; SFT on 81M takes minutes per run; SFT → GRPO is ≈ 6 RL runs (≈ 90 min each on a T4) |
| More seeds for C vs B (the equal-token comparison) | Whether the −0.023 C − B gap is real. With n = 3 the CI half-width is ≈ 0.05 | Per seed: stable 0.8B + C, B branches on a 4090 (≈ 1.7 h, ≈ $1.5) + 2–4 RL runs on T4s |
| Longer RL (e.g. 1,000 steps) on A, B, C at their picks | Whether the un-cooled arms catch up when RL runs longer (ProRL) | ≈ 3× a 300-step run per arm × seed |
| Headroom-controlled analysis of the existing 89 runs (Δ vs flatness with pre-RL pass@1 as a covariate; headroom-normalised gain) | Whether any flatness effect survives the confound (exploratory) | CPU only |
| Forgetting + update geometry + pass@64 from the existing RL final weights | The spec's missing Stage 4 analyses | Small GPU time. The weights are on the VM disks and in Kaggle outputs (the Hub is full) |
| Track S: harder tasks for B_S (an X1 analogue), a second seed, and a decision on C_S | Track S's sign with headroom | A100 or 4090 hours |
| Scale-up to 360M / 1.7B | The Phase 2 question, if GO | Costed in a NEXT_PHASE.md (not written) |
