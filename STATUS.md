# Phase 1 status

Updated: 2026-12-27 00:15 (Asia/Kolkata). Narrative version with figures: [docs/UPDATES.md](docs/UPDATES.md) (mirrored to Notion).

## Done since last update

- **Stage 0b (Runpod move) — §3 done.** Benchmark verified on a free Colab T4, then run on an RTX 4090 with the prompt's
  `bench.sh` (`a7389f6`): nano best mb32 × accum4 compile **176,015 tok/s**, 135M best mb16 × accum8 compile
  **85,184 tok/s**. Decision in `analysis/STAGE0B_RUNPOD.md`: **RTX 4090 for Track N and Track S**, compile on. Pod terminated.
- **§4.1** Sweep specs: warmup 8M, mb32 × accum4, compile; amendment to `configs/stage2/LR_SWEEP_PREREG.md` (8M warmup,
  4090, no-upward-drift clause, seed-0 sweep resumes into stable). Test `tests/test_stage2_specs.py`.
- **§4.2** Final eval reads the whole of each eval set (`final_eval_batches`, non-identity). Test in `tests/test_pretrain.py`.
- **§4.3** Verifier reads the last `####` field; format reward only for integer / integer-list fields. `tasks/marker_scan.py`
  added; samples scanned (3/20 FineMath docs start a line with `####`; 0/20 for FineWeb-Edu, FineWeb-Edu-dedup, Cosmopedia).
- **§4.4** `train/hub_push.py` / `hub_pull.py` (idempotent by sha256), `run_pair --hub_repo`. Tests with a local store.
- **§4.5** `configs/make_track_n.py` → `stable_seed{0,1,2}.json`, `arms_seed{0,1,2}.json`; `train/runpod_chain.py`
  (sequential, resumable, Hub push every 15 min); `runpod/track_n.sh`; `analysis/lr_pick.py` (the LR rule, mechanical).
  Seed-0-first execution order pre-registered in `docs/UPDATES.md`.
- **§5** `runpod/PLAN.md` written. **27 + 3 CPU tests pass** (`python -m unittest discover -s tests`).

## Running now (kernel ids, account, ETA)

- `vivekgupta008/cooldown-phase1-s1-marker-scan` — Kaggle CPU, streams 20,000 docs each of FineWeb-Edu and FineMath-4+ to
  count line-initial `####` and candidate markers. Free (no GPU quota).
- `gvivek008/cooldown-phase1-s2-sweep-smoke2` — queued Kaggle T4 smoke of the local-disk staging; no longer gates anything.
- **No Runpod pods.**

## Blocked

- Every paid launch waits for the human's go (`runpod/PLAN.md`).

## Needs human decision

1. **Approve launch 1?** One RTX 4090 pod: LR sweep → seed-0 stable → seed-0 arms B, C. ≈ 2.8 GPU-h, **≈ $2.50**
   ($3.13 with 25% contingency).
2. **Hugging Face checkpoint repo** name (and private, recommended), plus Runpod secrets `hf_token` (write) and
   `kaggle_api_token`, added by the human; the agent only references them.
3. **A100 benchmark:** recommend **skip** ($0.90; the decision rule cannot pick it unless it is ≥ 2.35× a 4090).
4. **LR rule, clause 3 (found while implementing it):** "within 2% of the best final val loss among the three seed-0 runs"
   counts unstable runs as the best. A 4e-3 run that spikes yet ends lowest would disqualify 1e-3 and 2e-3 and force
   the re-sweep. Proposed amendment: take the best among runs that pass clauses 1, 2 and 4. Changing a pre-registered
   rule needs your yes; until then `analysis/lr_pick.py` applies the rule as written.
5. **Answer marker (`####`):** recommendation pending the Hub scan above; sample rate so far 3/20 FineMath documents.

## Spend

Runpod: **$0.41 used of the $50 cap** (RTX 4090 benchmark pod, ~28 min). Planned total for Phase 1: $15.41
($19.17 with contingency) — see `runpod/PLAN.md`.

## Quota used per account this week

Kaggle: `vivekgupta008` and `gvivek008` 0.00 / 30.00 GPU h (CPU kernels are free); refresh 2027-01-02 00:00 UTC.

## Next 48 h

- On "go": launch 1 on Runpod; apply the LR rule; seed-0 stable, B, C; `analysis/STAGE2.md`.
- Meanwhile (CPU, free): §8 exploratory SmolLM2 GRPO code under `rl/` with CPU tests, then a Kaggle smoke; Track S
  checkpoint conversion; marker decision write-up into `analysis/STAGE1.md`.
