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
