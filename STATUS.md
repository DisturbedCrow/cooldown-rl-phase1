# Phase 1 status

Updated: 2026-12-27 03:16 (Asia/Kolkata). Narrative version with figures: [docs/UPDATES.md](docs/UPDATES.md) (mirrored to Notion).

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

- `vivekgupta008/cooldown-phase1-s1-marker-scan` — Kaggle CPU, counts line-initial `####` and candidate markers in
  20,000 docs each of FineWeb-Edu and FineMath-4+. Free.
- `gvivek008/cooldown-phase1-s2-sweep-smoke2` — queued Kaggle T4 smoke; no longer gates anything.
- **No Runpod pods yet.** Pod 1 starts when `runpod/PREFLIGHT.md` is all PASS.

## Blocked

- Nothing blocked on the human. Pod 2 (seed 1) waits for its start condition (seed-0 stable past 0.4B tokens and healthy).

## Needs human decision

- None open. (Track S, seed 2, arms B′/F/E and GRPO on a 4090 come back with measured numbers at the end of this round.)

## Spend

Runpod billed so far: **$0.41 of the $50 cap** (balance $10.00 → $9.59; RTX 4090 benchmark pod). This round's limit
without asking: **$5** (pod 1 ≈ $2.50, pod 2 ≈ $1.85, estimates at $0.89/h).

| Item | Estimate | Billed |
| --- | ---: | ---: |
| Stage 0b benchmark pod | — | $0.41 |
| Pod 1 (seed0-a): sweep → stable s0 → B, C → D | $2.50 | — |
| Pod 2 (seed1): stable s1 → B, C → D | $1.85 | — |

## Quota used per account this week

Kaggle: `vivekgupta008` and `gvivek008` 0.00 / 30.00 GPU h (CPU kernels are free); refresh 2027-01-02 00:00 UTC.

## Next 48 h

- Pod 1 (launch 1) as soon as `runpod/PREFLIGHT.md` is all PASS; monitor with `analysis/monitor.py`; sweep → pick →
  `analysis/STAGE2.md` §sweep within 15 minutes of the pick.
- Pod 2 (seed 1) when its start condition is met.
- Free lanes in parallel: RL T4 smoke on Kaggle (`rl.smoke`), then the exploratory SmolLM2 RL run; pre-RL measurements
  on seed-0 A/B/C/D once pod 1 has pushed the arms; Track S checkpoint conversion; marker-scan rates into `STAGE1.md`.
