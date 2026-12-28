# Track S: C_S re-run, pre-registered 2026-12-28 01:52 IST (before the re-run starts)

## What was seen before writing this

Pod S (`p6s4r6cbbkibu6`, RTX 4090, code `134fe18`) trained s-C, the constant-LR arm (peak 3e-3 held from the re-warm to
0.5524B tokens), and it **diverged**. The loss was finite up to step 1,108. Grad-norm was 1.13 at step 1,107 and
0.55 at step 1,108, against a typical 0.1–0.25. From step 1,109 (≈ 291M tokens) the loss was NaN, and it stayed NaN
for the remaining ≈ 1,000 steps.

Files: `results/stage3/track-s/s-C/`.
- The early-stop watch covers stable runs only, so s-C ran to the end.
- D_S (the merge of s-C's 20 snapshots) is NaN. The snapshots up to 277M tokens are finite.
- B_S (same branch point, linear decay) finished with 0 non-finite steps, full val_mix 2.315.
- The pod's measurement step failed: CUDA OOM on A_S, with another process holding 5 GB. It has nothing to do with
  the divergence.

## Decision (human, 2026-12-28 ≈ 01:40 IST)

"Re-run C_S once on azure using best machine." Then "after RL frees them". Then "make this done till 11 am".

## The re-run

- **Job:** `train.runpod_chain --plan tracks_c2`.
  - s-C's job exactly: `configs/stage3/track_s.json` entry `s-C`, with the same config, seed, data and branch point
    (`s-stable` from the checkpoint repo).
  - It runs under the new name **`s-C-r2`**.
  - s-C stays in the record unchanged as attempt 1.
  - The CPU rehearsal test asserts both points: the same job config as s-C, and s-C's repo folder untouched.
- **Machine:** one Azure Spot A100 80 GB (`Standard_NC24ads_A100_v4`, southeastasia), fp16 autocast + GradScaler as on
  the 4090 (`train/pretrain.py` always uses fp16). The software is pod S's: torch 2.8.0+cu129, transformers 4.57.6.
  The pod checks run first: data hashes, the manifest, and the throughput warm-up.
- **Not bit-identical:** a different GPU gives different floating-point rounding, so the trajectory will not match
  s-C's bit for bit. The same seed means the same data order and the same branch point.
- **Early stop:** the stable-run stability clauses of `LR_SWEEP_PREREG.md` watch the run (`certain_failure`):
  - clause 1: non-finite steps above 1% of the planned steps (> 19);
  - clause 2: a loss above 1.5 × the running minimum.
  The run is stopped as soon as one has certainly failed.
- **Then:**
  1. D = uniform merge of s-C-r2's 20 snapshots, as **`s-D-r2`**.
  2. `analysis.measure.run` on A_S, B_S, C_S-r2 and D_S-r2, with pod S's arguments (`--task_marker "Final answer:"
     --micro_batch 2 --no_spectra_values`, val_mix loss set; the A100 has 80 GB), into `runs/measure-s-r2`.
  3. `rl.calibrate` (same grid and sizes as pod S's A_S and B_S) on C_S-r2 and D_S-r2, into `runs/calib-s-r2`.

## How it is read (fixed now)

- **s-C-r2 finishes with ≤ 1% non-finite steps and no clause-2 spike:** C_S = s-C-r2 and D_S = s-D-r2 for every Track
  S comparison. s-C (attempt 1) is reported as a divergence on the 4090, with its step and cost.
- **s-C-r2 is stopped by a clause:** C_S is recorded as **unstable at constant 3e-3 on 135M (2 of 2 attempts)**, with
  both divergence points. Nothing is re-tried, and no LR is changed. Whether D_S is built from the finite snapshots
  (77M–277M tokens), or Track S goes on with A_S and B_S only, is the human's call (a dated amendment if so).
- **Either way:** the cost and the machine are reported. No H1/H2 claim is made from Track S's single seed beyond
  "same sign / not".

## Result and exploratory follow-up (dated 2026-12-28 07:42 IST, written before any number below exists)

**Result (the pre-registered reading applies).**
- s-C-r2 was stopped by **clause 2 at step 1,982**: loss 3.3485 > 1.5 × running min 2.1964; grad-norm 6.13.
- It had passed step 1,109 cleanly (loss 2.391). Then came a burst of 8 non-finite steps at 1,757–1,766, all skipped by the GradScaler; grad-norm rose to 0.3–0.7 and the loss drifted up from ≈ 2.35 to 2.45–2.6 before the spike. 9 non-finite steps in total.
- So **C_S is unstable at constant 3e-3 on 135M: 2 of 2 attempts**. Attempt 1: NaN from step 1,109 (4090). Attempt 2: spike at step 1,982 (A100), after an Azure Spot eviction and resume at step 950.
- Nothing is re-tried, and no LR is changed.
- Using a D_S built from finite snapshots, or going on with A_S and B_S only, is **the human's call**.

**Exploratory, prepared while the human sleeps.** This is labelled exploratory everywhere, and it is not used for any pre-registered Track S statement unless the human adopts it with a dated amendment.
- **Cx** (candidate C_S) = s-C-r2's last snapshot before the instability: `tokens_000452428800.pt`, ≈ step 1,726, before the first non-finite step of the burst (1,757).
- **Dx** (candidate D_S) = uniform merge of s-C-r2's 16 snapshots from 77.4M to 452.4M tokens (`train/merge.py`, k = 16), saved as `s-D-r2x`.
  - Pre-registered D was a 20-snapshot merge ending at 552M; 20 finite pre-instability snapshots do not exist.
- **Measured** with pod S's arguments, together with A_S and B_S, into `runs/measure-s-r2`. A_S and B_S are needed anyway: pod S's measurement ran out of memory.
- **Calibrated** with pod S's grid, into `runs/calib-s-r2/{Cx,Dx}`.
- **Track S RL** at both Track N picks: `rl-s-Cx-lr*`, `rl-s-Dx-lr*`, on the A100.
- **Caveat:** Cx saw ≈ 452M tokens against B_S's 552.6M (≈ 100M fewer), so B_S − Cx is not the pre-registered equal-token comparison.
