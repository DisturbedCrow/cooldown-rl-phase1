# Phase 1 status

Updated: 2026-12-27 05:10 (Asia/Kolkata). Narrative version with figures: [docs/UPDATES.md](docs/UPDATES.md) (mirrored to Notion).

## Done since last update

- **Launch-1 prompt §1 (decisions applied).** Launch 1 GO; checkpoint repo `vivek008g/cooldown-rl-phase1-ckpts`
  (private; the prompt's `DisturbedCrow/...` cannot exist: the Hugging Face account is vivek008g, chosen by the human);
  A100 benchmark skipped; clause-3 amendment and the pre-registered stable-run fallback in
  `configs/stage2/LR_SWEEP_PREREG.md` (dated 2026-12-27 01:10 IST, before any sweep run; `400e54b`); `####` kept.
- **§2 pre-flight code** (`cada66f`): whole-pod plans in `train/runpod_chain.py` (`--plan launch1`, `--plan seed`),
  background Hub pusher (failures retried, 3 in a row stop the chain), early stop of a stable run only on a certain
  clause-1/2 failure, 7 pod start checks (`train/pod_checks.py`), `train/merge.py` (arm D), `--rehearsal`,
  `--dry_run`, progress line every 20 steps, `configs/audit_track_n.py`; pod self-terminates when the chain ends.
- **Three bugs found by the pre-flight, fixed before any pod:** (1) the data notebook's unversioned output is the
  empty quick-save version 2: now pinned to version 1 (manifest identical to the committed one); (2) on the real Hub
  the "folder does not exist" 404 arrives lazily, so every new job's first push would have failed; (3) one commit per
  file would hit the Hub commit-rate limit: one commit per push now.
- **Lanes merged** (worked in parallel in separate git worktrees): `rl/` GRPO code (Dr.-GRPO loop, calibration,
  smoke; vLLM path untested until the T4 smoke), `analysis/measure/` (Hessian trace, λ_max, density, entropy/ECE,
  interpolation, spectra), `analysis/monitor.py` + `analysis/fig_stage2.py` (live monitor, Stage 2/3 figures).
- Runpod secrets `hf_token` and `kaggle_api_token` added by the human.

## Running now (kernel ids, account, ETA)

- **Pod 1 `seed0-a`** (`hrgivl5txuoid9`): LR sweep done (pick 2e-3, `analysis/STAGE2.md`); seed-0 stable running
  (0.40B tokens at 23:27 UTC, 0 non-finite, no spike, no drift, 168k tok/s), then B, C → D. ETA ≈ 00:55 UTC.
- **Pod 2 `seed1`** (`urf4vlglxruygg`) and **pod 3 `seed2`** (`a9podngh0h0ymp`): created 23:28–23:30 UTC after
  the start condition was met (seed-0 stable at 0.404B, healthy). Code `b0bfef4` (checked on a Colab T4 first).
  All 7 pod checks PASS on both (warm-up 175.5k / 175.9k tok/s). Stable runs started 23:37 UTC; then B, C → D →
  B′, F, E05, E10, E25, E50 → measurements (cap 4 min/model) → fp16 export to Kaggle. ETA ≈ 04:30 UTC.
- **Pod 4 `seed0-b`** (not yet created): seed-0 B′, F, E05–E50 + seed-0 measurements + pass@k calibration +
  export, created when seed-0 stable finishes (~00:05 UTC).
- Kaggle (free): `vivekgupta008/cooldown-phase1-s2-convert-s` (CPU, Track S conversion, full check on 524k tokens);
  `vivekgupta008/cooldown-phase1-rl-smoke` (T4, queued since 22:05 UTC); `vivekgupta008/cooldown-phase1-s1-marker-scan` (CPU).
- Colab T4: the same GRPO step-time smoke (`rl.smoke`, code `b0bfef4`), running since 23:06 UTC because the Kaggle
  copy was still queued.

## Blocked

- **Failed first attempt, pods 2-4 (2026-12-27, recorded as required):** `seed1` (`urf4vlglxruygg`), `seed2`
  (`a9podngh0h0ymp`) and `seed0-b` (`r7gofa61uahash`) each died about a minute into their first job with
  `torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 6.00 GiB` in `pretrain.evaluate` (the first periodic
  eval: fp32 logits of 32 × 1024 × 49,152 on top of ~19 GB of training memory on a **24 GB** RTX 4090; pod 1 happens
  to have a 48 GB variant and was unaffected). Logs: `runs/n-s1-stable/stdout.log`, `runs/n-s0-Bp/stdout.log` in the
  checkpoint repo. The chains exited with code 1 and the pods terminated themselves after the 10-minute grace, as
  designed (cost ≈ $1.00 for the three). Not caught earlier because the benchmark and the pod warm-up check ran
  without evals and the rehearsals use a tiny model. **Fix (`91da04e`):** evals run 8 rows per forward (identical
  values; test), the pod warm-up check now runs real-size evals, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.
  Pods 2-4 are re-run with the fix after its Colab T4 check.

## Needs human decision

- None open. **Human instruction 2026-12-27 ~04:15 IST (verbatim):** "I added 10$ more, do the complete phase 1 since now
  we have enough credits follow prompt properly, check code by running once in collab quickly before running in
  runpod". Plan from that: all Track N pretraining on Runpod (seeds 0-2 × arms A, B, B′, C, D, E05-E50, F), pre-RL
  measurements of every arm on the pods, fp16 weights exported to private Kaggle datasets for Stage 4, Track S if the
  balance allows; Stage 4 GRPO on free Kaggle in the pre-registered order (calibration, seed-0 A/B/C first). Stage 4 in
  full is ~66 GRPO runs (~200 T4-hours vs 60 free per week; ~$60 on a 4090), so its remainder comes back with
  measured step times and prices. Code for pods 2-4 (`81124ea`) was checked on a Colab T4 first
  (`colab/gpu_check.ipynb`: train fp16+fused+compile, branch, merge, measure, calibrate: ALL PASS).

## Spend

Runpod balance **$18.91** at 2026-12-27 04:20 IST ($9.56 + $10 added by the human − $0.65 billed for pod 1 so far).
Billed before pod 1: $0.44. Phase 1 cap $50.

| Item | Estimate | Billed |
| --- | ---: | ---: |
| Stage 0b benchmark pod | — | $0.41 (+$0.03 after) |
| Pod 1 seed0-a: sweep → stable s0 → B, C → D | $2.70 | running |
| Pod 2 seed1: stable → B, C, D, B′, F, E05-E50 → measure → export | $4.40 | running |
| Pod 3 seed2: same | $4.40 | running |
| Pod 4 seed0-b: B′, F, E05-E50 → measure s0 → calibrate s0 → export s0 | $3.20 | — |
| Track S (if the conversion is clean and the balance allows) | $3.50 | — |

## Quota used per account this week

Kaggle: `vivekgupta008` and `gvivek008` 0.00 / 30.00 GPU h (CPU kernels are free); refresh 2027-01-02 00:00 UTC.

## Next 48 h

- Pod 1 (launch 1) as soon as `runpod/PREFLIGHT.md` is all PASS; monitor with `analysis/monitor.py`; sweep → pick →
  `analysis/STAGE2.md` §sweep within 15 minutes of the pick.
- Pod 2 (seed 1) when its start condition is met.
- Free lanes in parallel: RL T4 smoke on Kaggle (`rl.smoke`), then the exploratory SmolLM2 RL run; pre-RL measurements
  on seed-0 A/B/C/D once pod 1 has pushed the arms; Track S checkpoint conversion; marker-scan rates into `STAGE1.md`.
