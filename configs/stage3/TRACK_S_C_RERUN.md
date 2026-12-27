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
