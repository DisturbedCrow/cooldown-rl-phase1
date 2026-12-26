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

- **Runpod pod `seed0-a`** (id `hrgivl5txuoid9`, 1 × RTX 4090, 48 GB variant reported by `nvidia-smi`, $0.90/h
  incl. 40 GB disk). Created 2026-12-27 03:20 IST (21:50 UTC); restarted once at ~22:00 UTC because the pod's
  environment variables were not applied on creation (the console's raw env editor needs "Update Variables"; nothing
  had run). All 7 pod start checks PASS on the pod: 1 GPU, 42.7 GB free, Hub write probe, Kaggle manifest match,
  16 shards sha256 OK (179 s), eval token counts exact, **warm-up 171,571 tok/s** on real data with compile.
  Chain `--plan launch1` started 22:03:25 UTC; ETA ≈ 2.6 h (sweep ≈ 45 min → pick → stable → B, C → D).
- `vivekgupta008/cooldown-phase1-rl-smoke` — Kaggle T4 (free quota): 10 GRPO steps per backend (hf, vllm) on
  SmolLM2-135M, the step-time table. Pushed 22:04:55 UTC; if not started by 00:05 UTC, say so here and price a 4090.
- `vivekgupta008/cooldown-phase1-s1-marker-scan` — Kaggle CPU, marker counts in 20,000 docs per source. Free.
- `gvivek008/cooldown-phase1-s2-sweep-smoke2` — queued Kaggle T4 smoke; no longer gates anything.

## Blocked

- Nothing blocked on the human.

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
| Pod 2 seed1: stable → B, C, D, B′, F, E05-E50 → measure → export | $4.40 | — |
| Pod 3 seed2: same | $4.40 | — |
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
