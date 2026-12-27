# Stage 4 RL learning-rate sweep: pick rule and run plan (pre-registered)

**Written 2026-12-27 12:45 IST, before any full (300-step) Stage 4 run.** The spec (§6.2) fixes the grid and the arms
but does not say what "best LR" means; this file fixes it before any sweep result exists. It changes no hypothesis,
arm, seed count, recipe setting or decision rule in `EXPERIMENT_SPEC.md`.

## What already exists (disclosed)

One pilot, `vivekgupta008/cooldown-phase1-s4-pilot-n-s0` (Kaggle, 2 × T4, vLLM backend), ran seed-0 A and B at RL LR
1e-5 for 15 minutes (49 and 48 steps) to check the pipeline and the step time. Its evals (512 problems, pass@1 at
T = 1.0): A 0.229 at step 0 → 0.520 at step 25; B 0.712 → 0.788. No other LR has been run. The pilot's steps are
the first steps of the two seed-0 1e-5 runs, which resume from its checkpoints (same config; only the time limit
differs). The pilot informs no LR choice: it ran one LR only.

## Grid

{3e-6, 1e-5, 3e-5} × arms A (stable checkpoint) and B (linear cooldown) × seeds 0, 1, 2 = 18 runs. Recipe exactly as
spec §6.2 and `rl/grpo.py` defaults: Dr.-GRPO loss, group 8, 64 prompts per step, 256 new tokens, T = 1.0, clip 0.2,
KL 0, constant LR, 300 steps, eval every 25 steps (and at step 0) on the same 512 held-out problems. Task config:
`configs/stage4/task_config_track_n.json` (frozen by the Stage 3 calibration). Backend vLLM for every run.

## Pick rule

- A run **counts** if it reaches step 300 with at most 1% of steps skipped for non-finite values.
- For each of A and B separately, the **best RL LR** is the LR with the highest **mean over seeds of pass@1 at
  T = 1.0 at step 300** (8 samples per problem, 512 problems: the H2 primary metric). Only LRs with all three seeds
  counted are eligible. No tie-break: the full table (every LR, seed, metric) is reported, so a near-tie is visible.
- If no LR is eligible for an arm, stop and report to the human before running other arms.

## Then

The other arms run at **both** picks (once if the two picks are equal), seeds 0–2: C, D, B′, F, E05, E10, E25, E50.
If quota runs short, the spec's cut order applies (E keeps 3 lengths first, then B′, F). After that come the KL = 1e-3
robustness runs on A and B.

## Execution order (does not change any rule)

The 18 runs are split across both Kaggle accounts and run at the same time (seed-0 runs first in each lane), so the
sweep finishes in one wave. `rl/pair_job.py` runs jobs one after another on each T4 until the session deadline; an
unfinished run resumes in the next session; a finished run is never retrained.

## Amendment 2026-12-28 01:52 IST: RL hardware (no rule, pick or cut changes)

- **Why:** the human set an 11:00 IST deadline for all RL. Azure's Spot quota (40 vCPUs) cannot hold both the
  remaining T4 work and the A100 the Track S re-run needs. So the RL jobs still to run are dispatched to whichever
  Azure GPU frees first: the 4 Spot T4s or GRPO slots on the Spot A100 80 GB.
- **What stays the same:** the code, the recipe, the seeds, fp16 autocast + fp16 vLLM (`rl/grpo.py`,
  `rl/generation.py`), the counting rule (step 300, ≤ 1% skipped) and the picks.
- **What changes:**
  - Every run records its GPU.
  - Stage 4 tables report it per run and mark A100 runs.
  - The paired-by-seed differences are also given restricted to pairs run on the same GPU type.
- **Hardware check (exploratory):** if capacity remains, one T4-finished job is repeated on the A100 to size the
  hardware effect next to the seed-to-seed spread.
