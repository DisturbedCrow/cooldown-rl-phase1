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

**Amendment 2026-12-27 00:20 IST, written before any sweep run started** (the only Stage 2 runs so far are two
10-step Kaggle smokes, `s2-sweep-smoke` and the queued `s2-sweep-smoke2`; no 100M-token sweep run has begun):

1. **Warmup 1M → 8M tokens** (human decision). 1M tokens is about 8 optimizer steps at 131,072 tokens/step, which
   could make 4e-3 look unstable for a reason the stable run (1% of 0.8B = 8M warmup) will not have. With matching
   warmup, the seed-0 sweep run at the chosen LR is the first 100M tokens of the seed-0 stable run.
2. **Hardware moves to one Runpod RTX 4090** (human decision: one track = one hardware class). Every Track N run
   uses micro-batch 32 × accumulation 4 (131,072 tokens/step, unchanged), fused AdamW and `torch.compile`, chosen
   by the Stage 0b benchmark (176,015 tok/s; `results/stage0/runpod-bench-rtx-4090.json`). The hardware does not
   enter the selection rule.
3. **Added stability clause 4:** *No upward drift: the mean training loss over the final 20% of the run is not above
   the mean over the preceding 20%.*
4. **Resume into the stable run:** the seed-0 sweep run for the chosen LR is resumed (not restarted) into the
   seed-0 stable run by raising `total_tokens` from 100M to 0.8B, which `train/pretrain.py` permits (only
   `total_tokens` may differ on resume). Seeds 1 and 2 start their stable runs from scratch with the same config.

Clauses 1–3 of the rule above are otherwise unchanged; the tolerance and noise-run rules are unchanged.

**Amendment 2026-12-27 01:10 IST, written before any sweep run started** (still only the two 10-step Kaggle
smokes; no Runpod pod exists). Approved by the human in the launch-1 prompt (§1.4), after the agent found the flaw
while coding the rule as `analysis/lr_pick.py`:

5. **Clause 3 reworded.** It now reads: *final full `val_mix` loss within the tolerance of the best among the seed-0
   runs that pass clauses 1, 2 and 4.* Reason: under the old wording an unstable run could set the bar. A 4e-3 run
   that spiked (failing clause 2) yet ended with the lowest loss would have disqualified 1e-3 and 2e-3 and forced a
   re-sweep, although neither of them had any problem. If no seed-0 run passes clauses 1, 2 and 4, no LR is stable,
   and the existing "rerun at {5e-4, 1e-3}" rule applies. Tested in `tests/test_lr_pick.py`
   (`test_a_spiking_run_with_the_lowest_loss_does_not_set_the_bar`, `test_no_eligible_run_means_no_pick`).
6. **Pre-registered fallback for the stable run** (prompt §2.7). All four sweep runs' checkpoints stay in the
   checkpoint repo (`vivek008g/cooldown-rl-phase1-ckpts`, private) until Phase 1 ends. When the seed-0 stable run
   ends, clauses 1, 2 and 4 are applied to its whole 0–0.8B training log by the same code (`lr_pick.checks`); the
   chain also stops it early on a clause-2 spike or once non-finite steps pass 1%. If the stable run at the chosen
   LR fails any of them, its arms are not started. Instead, the fallback is to resume the **next-largest stable LR's**
   seed-0 sweep checkpoint into a new stable run, with no re-sweep. That fallback is a new paid run, so it is
   presented with its cost and waits for the human's yes. If no other LR was stable, the result is reported and the
   sweep rule's rerun applies. The failed run stays in the record.

Clauses 1, 2 and 4, the tolerance and the noise-run rule are unchanged by this amendment.
