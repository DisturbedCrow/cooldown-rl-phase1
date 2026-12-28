# Phase 1.5 pre-registration: decision rules, gates and wave designs

**Written 2026-12-29 00:30–01:10 IST, before any Phase 1.5 GPU step.** Source: the human's Phase 1.5 prompt
(`claude-code-prompt-phase15.md`, edited 2026-12-29 by the human's instruction: all waves on Azure Spot; Kaggle and
Colab only for small jobs on one account each). Rules R1–R9 and gates G2–G6 are the prompt's, copied verbatim in
meaning; where the prompt leaves a detail open, the **operational definition** below fixes it now, before any data.
Changes after a wave starts are dated amendments at the end of this file, with the reason and the state of the
data when they were made.

## What had been seen when this was written

- Every Phase 1 result (the dossier `docs/REVIEW.md`, `analysis/STAGE4.md`, `analysis/STAGE3_S.md`): the H2 table,
  the step-300 curves of every run, the pre-RL pass@k, the measurements. These are *inputs* of the rules, by design.
- **No Phase 1.5 number of any kind.** No run, measurement, calibration or SFT step of this phase existed.
- Facts checked on 2026-12-29 that shape the designs: (1) **no Phase 1 RL run kept its step-300 optimizer state**
  (`rl/pair_job.prune_finished` deletes `trainer_state.pt` of a finished run on Kaggle and on Azure; only two evicted
  runs have one, at steps 100–125); (2) the checkpoint repo `vivek008g/cooldown-rl-phase1-ckpts` is full (403 since
  2026-12-28 04:38) and holds the final weights of 25 of the 91 RL runs; the others are on the deallocated Azure VM
  disks or in Kaggle kernel outputs.

## Common definitions (every rule)

- **Metric.** `pass1` of `eval.jsonl` (pass@1 at T = 1 from 8 samples, 512 held-out test-split problems of the run's
  frozen task config, `eval_seed` 0), mean over the 3 pretraining seeds of an arm ("seed mean"). Greedy pass@1 and
  pass@8 are reported beside it and drive nothing.
- **Arm at an LR** = the 3 runs (seeds 0, 1, 2; seeds 3–5 added in W6) with the same task config, init arm and RL LR.
- **Step grid.** Evals every 25 steps and at step 0. A *boundary* is a step S that is a multiple of 300.
- Every rule application appends one JSON line to `results/phase15/decisions.jsonl`
  (`time, rule, inputs, outcome, runs_affected`), written by `analysis/phase15/decide.py`, never by hand.

## R1 — saturation (how long RL runs)

A *comparison set* is a set of arms compared pairwise on one task set, each at its assigned LR, all seeds. Runs of a
set are extended **in lockstep, in segments of 300 steps**, to a cap of **1,500 steps**.

At every boundary S, over the **window W = the 8 eval points with step in (S − 200, S]** (S − 175, …, S):
- per arm: `rise200` = 200 × the least-squares slope of the seed-mean curve on W; `range200` = max − min of the
  seed mean on W. **Flat** iff `rise200 < 0.010` and `range200 < 0.020`.
- per pair (B−A, B−C, B−D, and C−A where both exist; gap = seed mean of the first minus the second at each point):
  `gaprise200` = 200 × the slope of the gap on W. **Settled** iff `|gaprise200| < 0.010`.
- per run: **signal-dead** iff `zero_adv_group_frac > 0.90` on every one of the 50 steps S − 49, …, S (steps.jsonl).
  An arm all of whose runs are signal-dead counts as flat.

**Continue the whole set for another 300 steps if any arm is not flat or any pair is not settled**, until the cap.
Stop when every arm is flat and every pair settled, or at 1,500. Never extend one seed or one arm of a set alone. At
the cap with a pair still moving: report "not saturated at 1,500 steps" with `gaprise200` and the naive catch-up
estimate gap ÷ (gaprise200 / 200) in steps; no extrapolated claim. The **saturation step** of a set is the boundary at
which R1 stopped it.

**How the extensions are run (operational; see amendment A1).** Because no step-300 optimizer state exists, every
W3c run is a **fresh run from its pretrained init with the same config as its Phase 1 run** (same seed, LR, task
config, recipe; `steps` is not part of a run's identity) that stops at each boundary (`--max_steps_this_segment`)
and keeps its full checkpoints (weights + optimizer + GradScaler state), so each later segment continues the same
prompt stream (`rl_batch(seed, step)`) and the same optimizer state. The Phase 1 step-300 values stay the Phase 1
table; the re-run's step-300 values against Phase 1's are a same-seed re-execution replicate (reported with R7,
exploratory).

## R2 — entropy collapse

At each boundary, per run: **collapsed** iff (mean `entropy` of steps.jsonl over steps S − 24…S) `< 0.005` **and**
`pass1(S)` `<` (the run's own pre-RL pass@64 − 0.10) **and** (mean `zero_adv_group_frac` over S − 24…S) `> 0.80`.
Pre-RL pass@64: `results/stage3/passk-colab/<model>` (512 eval problems × 64 samples; same frozen task config) or the
W1 measurement where a model is not there (X1, new task sets). Collapse changes no main run. It triggers exactly one
exploratory **rescue per collapsed arm**: all seeds of that arm resumed from their step-300 checkpoints (the W3c
re-runs' own) under `results/phase15/rescue/` with `kl_coef=0.01`, 300 steps, reported in its own section and never
mixed into a main comparison. No collapse, no rescue.

## R3 — LR grid edge

A pick is valid only if interior: both neighbours (×3, ÷3) are worse or equal at step 300 (seed mean). A's pick 3e-5
is the grid edge, so **W3a runs A at 1e-4 × 3 seeds, 300 steps, before any W3c run of A**. Then, with
Δ = seed mean pass1(1e-4, step 300) − seed mean pass1(3e-5, step 300) (3e-5: the Phase 1 sweep runs):
- Δ > +0.028 (2 × seed sd): A's pick moves to 1e-4 (amendment), and A at 3e-4 × 3 seeds runs; the same test is applied
  to 3e-4 vs 1e-4 (at most two extra grid points; if 3e-4 also wins, report "A's optimum above 3e-4" and keep 3e-4);
- |Δ| ≤ 0.028: keep 3e-5; 1e-4 is reported as the edge check;
- Δ < −0.028: keep 3e-5; the pick is interior.
Every other arm keeps its Phase 1 assignment. For extensions and new task sets, each arm runs at **its own best
step-300 LR among those already run on that task set** (ties → the smaller LR), recorded as an amendment when used:
on the main tasks B 1e-5, C 3e-5 (0.821 vs 0.779), D 3e-5 (0.842 vs 0.821), A 3e-5 unless R3 moves it; on X1 (one
LR per arm was run) A 3e-5, B 1e-5, C 1e-5, unless A's main-task pick moves (then A on X1 uses the moved pick, with
an amendment saying so). The main comparison is reported at these LRs and, as robustness, at a common LR (1e-5 and
3e-5 where both exist). No LR schedule, warmup or KL coefficient in a main run (switches for R2 and W5 only).

## R4 — calibration of a new task set

`rl.calibrate` sweep (val split, 64 samples × 32 problems per cell, T = 1, 256 new tokens) on seed-0 A, C and B. Per
kind, pick the size where **B's pass@64 ∈ [0.30, 0.60] and A's pass@64 ≥ 0.10**; several → the one whose B pass@64
is nearest 0.45, then the smaller size. None: the smallest size with A's pass@64 ≥ 0.10 (B's headroom then stated).
A's pass@64 < 0.05 at every size: discard the kind, take the next candidate. The frozen config is written by
`rl.calibrate --freeze-r4` (never by hand), with the eval-set hash. **Max new tokens:** if B's `max_len_frac` > 0.10
at 256 on the chosen cell, the frozen config records `max_new_tokens: 384` before any RL, and `rl.grpo` refuses a run
of that config at another value.
**Early signal check:** after RL step 25 of seed-0 A on a new set, if `zero_adv_group_frac > 0.95` on every step
1–25, stop that set, step each chosen size down by one, re-calibrate, restart (one fallback at most; then report).

## R5 — equivalence

Margin **±0.02** on final pass@1 (at the saturation step of R1) for C−B, D−B (and B′−B, F−B where run). Paired TOST,
α = 0.05: per-seed differences d_s, mean d̄, sd s, n seeds; the 90% CI d̄ ± t(0.95, n − 1) · s/√n; **equivalent iff the
CI lies inside (−0.02, +0.02)**. Computed **once, after 6 seeds** (W6); if not equivalent and the CI straddles 0:
"not equivalent at ±0.02; difference ≤ CI bound". No further seeds to chase a verdict. (At n = 3 it is reported as
"underpowered at n = 3", never as a verdict.)

## R6 — divergence (pretraining; Track S C_S)

Diverged iff the loss is non-finite on ≥ 3 steps of any 50-step window, or exceeds 1.5 × its value at branch start.
Fixes, one pre-registered attempt at a time: (i) SmolLM2's real batch, read from the nanotron `config.yaml` of the
pinned pre-decay checkpoint (`micro_batch_size × batch_accumulation_per_replica × dp × sequence_length`), matched by
gradient accumulation at the same constant 3e-3; (ii) if (i) diverges too: "C_S infeasible at the original peak LR",
and Cx is the labelled exploratory stand-in. The LR is never lowered for C_S. If (i) is stable, B_S is re-trained at
the same batch (the 262k-batch B_S stays a reported replicate).

## R7 — replicate agreement

Hardware replicate (seed-0 A@3e-5 and B@1e-5, which ran on Kaggle T4s, re-run on the Azure A100 80 GB) and RL-seed
replicates (seed-0 A@3e-5 and B@1e-5 with `seed=1` and `seed=2`, Azure T4s; the original is RL seed 0). **Fail** iff
either hardware replicate's final pass@1 differs from its original by more than **0.03**, or the sd over RL seeds
{0, 1, 2} of final pass@1 exceeds **0.02** for A or for B. Fail → every CI of the report is recomputed with the pooled
variance (pretraining-seed + RL-seed components), said prominently. Pass → the decomposition is reported and the
Phase 1 CIs stand.

## R8 — SFT protocol

LR grid {1e-5, 3e-5, 1e-4}, constant, AdamW as in RL (β 0.9/0.999, ε 1e-8, wd 0, grad clip 1.0), no warmup, 300
steps × 64 gold examples (the RL prompts of that step, `rl_batch(seed, step)`, with their gold scratchpads from
`tasks.gen.format_example`; loss = mean token cross-entropy on the solution tokens + EOS). Pick per arm the LR with
the best in-distribution pass1 at step 300 (seed mean), interior rule as R3 (if 1e-4 wins, 3e-4 is added once).
Forgetting is reported at every LR. SFT vs RL: at **matched in-distribution pass@1** (linear interpolation on the
eval grid of the step at which each method reaches the other's final pass1) and at matched steps.

## R9 — budget

Before each wave: estimate = Σ runs × steps × measured s/step × $/h (Spot: T4 $0.17–0.18/h, A100 80 GB $0.97/h,
retail API 2026-12-29), written to STATUS. If spent + estimate > the cap ($80 Azure for this phase): stop and ask.
If a wave's measured rate is > 1.5 × its estimate after its first 2 runs: stop the wave, re-estimate, ask if the cap
would be passed.

## Gates for Phase 2 (verbatim; each evaluated only after the wave that decides it)

- **G2 — RL forgets little, equally.** W1: mean Δ val_fwe after RL < 0.02 nats for every arm at its pick, and no
  arm's Δ exceeds another's by more than 2 × seed sd. *Pass* → on-policy RL does not forget at this scale, cooldown or
  not. *Fail* (B forgets more) → the SFT story may already hold for RL; the thesis changes, report it.
- **G3 — The published SFT effect reproduces on our models.** W2: at matched in-distribution accuracy, B's
  forgetting (Δ val_fwe) exceeds C's by more than 2 × the paired-seed sd, and B − C in-distribution gain is ≤ 0 or
  within noise. *Pass* → the SFT-vs-RL contrast exists on the same checkpoints. *Fail* → **NO-GO for scaling the
  original question** until the reason is found (first suspect: SFT LR / steps too small — check ‖Δθ‖ and KL vs RL's).
- **G4 — Coverage conversion holds to saturation.** W3c: at the saturation step, final pass@1 is still explained by
  pre-RL pass@64 (logit-linear residuals within ±1.5 seed sd for every arm), and B − A at saturation is within ±0.03
  or the pair is reported as not saturated. *Pass* → the head-start reading stands. *Fail* → cooldown helps RL beyond
  coverage; a real positive effect, reported as such.
- **G5 — Plasticity on new skills.** W4: sign and size of B − C at saturation on the OOD set, with its CI. The gate
  is only that the CI excludes the undecidable band (|B − C| CI width < 0.06); if not, more OOD seeds before scaling.
- **G6 — Pipeline stability.** W3b/R7: replicates agree (hardware < 0.03, RL-seed sd < 0.02). *Fail* → pooled CIs
  everywhere and a note in every table.

**Decision:** GO if G2, G3 and G6 pass, with G4 and G5 fixing the framing; CONDITIONAL if G5 is undecidable;
NO-GO if G3 or G6 fails.

Operational details fixed now: "seed sd" = the sd over seeds of the arm's per-seed values (n − 1 denominator); in
G2 "2 × seed sd" uses the larger of the two arms' sds; "paired-seed sd" (G3) = sd of the per-seed paired
differences; the logit-linear fit of G4 is logit(final pass1) = a + b · logit(pre-RL pass@64) over all (arm, seed)
points of the set, residual per point, "seed sd" = the sd of the arm's final pass1.

## Wave designs

Run names: `p15-<wave>-n-s<seed>-<arm>-lr<lr>[-<variant>]` (the `-s<seed>` part is parsed for the init weights).
Results: `results/phase15/<wave>/<run>/`. All waves on Azure Spot (T4: southcentralus, centralindia; A100 80 GB:
southeastasia) through one queue (`tools/p15_dispatch.py`).

- **W0** (CPU; no paid step for code that is new in this phase until its tests pass and a 10-step GPU smoke matches
  Phase 1's first rows): pre-registration; extension test; RL-seed knob test; `updates_per_batch` k = 2/4 tests;
  `--measures loss` + `val_fwe`; pass@k after RL (`rl/passk_after.py`); `sft/sft.py`; OOD kinds with leak scans;
  `analysis/phase15/decide.py`; the dispatcher's Phase 1.5 queue.
- **W1** (A100): for every RL final checkpoint that exists (inventory first; runs whose weights are gone are listed,
  not re-run) and its pre-RL init: losses on `val_fwe`, `val_mix` (32 batches × 16 × 1,024 tokens, seed 4242) and
  `tasks` (Δ = after − before); pass@1/8/64 on the 512 eval problems (`rl/passk_after.py`, 64 samples); Hessian trace
  and entropy of the RL finals of A, B, C, D at the picks; and KL(π_final ‖ π_0) as the exact per-token KL over the
  vocabulary along π_final's greedy completions of the first 256 eval prompts (the same measure SFT logs). Decides G2.
- **W2** (A100): SFT, A/B/C/D × seeds 0–2 × LR {1e-5, 3e-5, 1e-4} (36 runs; R8 extras), main tasks, 300 steps. Decides G3.
- **W3a** (T4): `p15-w3a-n-s{0,1,2}-A-lr1e-4`, init `n-s<s>-stable.pt`, LR 1e-4, main tasks, 300 steps; R3.
- **W3b**: hardware `p15-w3b-n-s0-A-lr3e-5-a100`, `p15-w3b-n-s0-B-lr1e-5-a100` (A100, 300 steps); RL seeds
  `p15-w3b-n-s0-{A-lr3e-5,B-lr1e-5}-rlseed{1,2}` (T4, `--set seed=1|2`, 300 steps). R7, G6.
- **W3c** (T4): Set 1 main tasks A, B, C, D × 3 seeds at the R3 LRs (12 runs); Set 2 X1 A, B, C × 3 seeds (9 runs);
  R1 + R2 at every boundary; cap 1,500. Decides G4.
- **W4**: calibrate (R4) up to three OOD kinds (order gcd, base, mod, reverse, dedupe) on seed-0 A, C, B; freeze
  `configs/phase15/task_config_ood.json` with two kinds (and a both-low-coverage config if one qualifies, B pass@64
  ∈ [0.30, 0.50]); RL A, C, B × 3 seeds at R3 LRs + R1; SFT A, C, B × 3 seeds at each arm's R8 LR. Readings, written
  now: *cooldown costs plasticity* → B − C at saturation < 0 on OOD although B starts ahead; *cooldown is a head start
  only* → B − C ≥ 0 and the final follows the starting pass@64. Decides G5.
- **W5** (T4): `updates_per_batch` ∈ {2, 4, 8} × A, B × 3 seeds at the picks, 300 batches (18 runs). Prediction of
  the thesis: B's forgetting and B − A degrade monotonically with k while A's do not; per-seed slope test.
- **W6** (A100 pretraining, T4 RL): seeds 3, 4, 5: stable 0.8B → B, C branches (config diff vs seed 0 = `seed` only),
  D = merge of C's snapshots; measurements and pre-RL pass@64; RL A, B, C, D × seeds 3–5 at the picks, extended to
  Set 1's saturation step; R5 once on 6 seeds; dose mediation on 36 seed-level points.
- **W7** (A100): R6 on Track S at SmolLM2's real batch (B_S, C_S, D_S), measurements, a harder Track S task set
  (R4 with B_S pass@1 ≤ 0.70), RL A_S, B_S, C_S, D_S × two picks + R1, RL seeds 0–2 for A_S and B_S, SFT A_S/B_S.
- **W8**: analysis scripts, `docs/PHASE15.md`, the dossier, gates, `docs/PHASE2_DESIGN.md`.

## Amendments

**A1 (2026-12-29 01:00 IST, before any W3c step; pending the human's OK).** The prompt's R1 extends each run from
its step-300 checkpoint with its optimizer state. No such state exists (see "What had been seen"). Two ways out:
(a) re-run every W3c run from step 0 with the same config and continuous state (the design above; + ≈ 21 T4-h ≈
$4); (b) load the step-300 weights with a fresh AdamW state (no extra steps, but every extension starts with a
reset optimizer, a perturbation that the Phase 1 runs never had). (a) is pre-registered; (b) is used only if the
human chooses it, as a dated amendment, for every run of a set alike.

**A2 (2026-12-29 01:00 IST).** The human (2026-12-29 00:20): "do runs in parallel using full azure capacity". W3a
and W3b use only Phase 1's code path (`train.rl_pod` → `tools/colab_rl` → `rl.pair_job.command` → `rl.grpo`, the
exact job type of Phase 1's 89 RL runs; no Phase 1.5 code), so they start as soon as this file is committed, before
the rest of W0 is green. Every wave that uses Phase 1.5 code waits for its tests and its GPU smoke.
