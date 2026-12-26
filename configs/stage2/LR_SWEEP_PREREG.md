# Track N peak-LR sweep — pre-registered selection rule

Committed 2026-12-26, before any sweep run started. Brief §4.1: sweep {1e-3, 2e-3, 4e-3} on 100M tokens and
pick the largest stable LR.

**Runs** (identical except LR and, for the noise run, seed): nano_50m, 100M tokens, batch 131,072 tokens
(micro-batch 8 × accumulation 16 × 1,024), 1% warmup (1M tokens) then constant, AdamW β=(0.9, 0.95), wd 0.1,
clip 1.0, data stream seed 0. Plus 1e-3 with seed 1, to measure seed-to-seed noise.

**An LR is stable** when all three hold:
1. At most 1% of optimizer steps had a non-finite loss or gradient (fp16 GradScaler skips some steps while it
   calibrates; those are counted, not hidden).
2. No loss spike: after warmup, no step's training loss exceeds 1.5× the running minimum of training loss.
3. Final val_mix loss is within 2% of the best final val_mix loss among the three seed-0 runs.

**Pick** the largest stable LR. If none is stable, rerun the sweep at {5e-4, 1e-3} and report it. If the seed-1
run differs from seed 0 at 1e-3 by more than 2% in final val_mix loss, the 2% tolerance is below the noise floor:
report that, and widen the tolerance to 3× the observed seed difference before picking (this is the only
permitted change, and it is decided by the noise run, not by which LR it favours).

**Amendment 2026-12-26 22:30 IST, still before any sweep run:** all sweep runs (and every later Stage 2/3 run) use
`fused_adamw=True, compile=True`. The profile kernel measured +28% (nano) and +37% (135M) tokens/s with identical
final loss to the baseline (10.894 vs 10.894 nano, 10.888 vs 10.888 135M on random tokens, 0 non-finite steps), and
peak memory falls from 9.5 to 5.9 GB. Training data is copied to the session's local disk before training
(`train/run_pair.py --stage_root`), because the first smoke read it at about 7.5k tok/s from the input mount.
Neither change touches the selection rule above.
