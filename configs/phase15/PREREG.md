# Phase 1.5 pre-registration: decision rules, gates and wave designs

**Written 2026-12-29 00:20–00:36 IST (committed 00:36, `6be855f`), before any Phase 1.5 GPU step (the first started 00:37).** Source: the human's Phase 1.5 prompt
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

## Gates for Phase 2 (the prompt's text, verbatim; each evaluated only after the wave that decides it)

- **G2 — RL forgets little, equally.** W1: mean Δ val_fwe after RL < 0.02 nats for every arm at its pick, and no arm's Δ exceeds another's by more than 2 × seed sd. *Pass* → on-policy RL does not forget at this scale, cooldown or not. *Fail* (B forgets more) → the SFT story may already hold for RL; the thesis changes, report it.
- **G3 — The published SFT effect reproduces on our models.** W2: at matched in-distribution accuracy, B's forgetting (Δ val_fwe) exceeds C's by more than 2 × the paired-seed sd, and B − C in-distribution gain is ≤ 0 or within noise. *Pass* → the SFT-vs-RL contrast exists on the same checkpoints. *Fail* → our setup cannot reproduce the premise (too small, tasks too easy, or the effect needs larger moves): **NO-GO for scaling the original question** until the reason is found (first suspect: SFT LR / steps too small to move the model — check ‖Δθ‖ and KL vs RL's).
- **G4 — Coverage conversion holds to saturation.** W3c: at the saturation step, final pass@1 is still explained by pre-RL pass@64 (logit-linear residuals within ±1.5 seed sd for every arm), and B − A at saturation is within ±0.03 or the pair is reported as not saturated. *Pass* → the head-start reading stands. *Fail* (a persistent B − A gap at saturation on in-reach tasks with A's residual outside the band) → cooldown helps RL beyond coverage; a real positive effect, report it as such.
- **G5 — Plasticity on new skills.** W4: sign and size of B − C at saturation on the OOD set, with its CI. Either sign is a result; the gate is only that the CI excludes the undecidable band (|B − C| CI width < 0.06) — if not, more seeds on OOD before scaling.
- **G6 — Pipeline stability.** W3b/R7: replicates agree (hardware < 0.03, RL-seed sd < 0.02). *Fail* → pooled CIs everywhere and a note in every table.

**Decision:** GO to Phase 2 if G2, G3 and G6 pass (the contrast is real and the pipeline is stable), with G4 and G5 fixing the paper's framing; CONDITIONAL if G5 is undecidable (add OOD seeds first); NO-GO if G3 fails or G6 fails (fix the setup at this scale; it is cheap here and ruinous at 1.7B).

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

**A1 (2026-12-29 00:35 IST, before any W3c step; decided by the human in A4).** The prompt's R1 extends each run from
its step-300 checkpoint with its optimizer state. No such state exists (see "What had been seen"). Two ways out:
(a) re-run every W3c run from step 0 with the same config and continuous state (the design above; + ≈ 21 T4-h ≈
$4); (b) load the step-300 weights with a fresh AdamW state (no extra steps, but every extension starts with a
reset optimizer, a perturbation that the Phase 1 runs never had). (a) is pre-registered; (b) is used only if the
human chooses it, as a dated amendment, for every run of a set alike.

**A2 (2026-12-29 00:35 IST).** The human (2026-12-29, ≈ 00:25): "do runs in parallel using full azure capacity". W3a
and W3b use only Phase 1's code path (`train.rl_pod` → `tools/colab_rl` → `rl.pair_job.command` → `rl.grpo`, the
exact job type of Phase 1's 89 RL runs; no Phase 1.5 code), so they start as soon as this file is committed, before
the rest of W0 is green. Every wave that uses Phase 1.5 code waits for its tests and its GPU smoke.

**A3 (2026-12-29 00:47 IST, committed 00:48 `05a4654`; an independent methods review (Opus) of this file; state of
the data: W3a and W3b running since 00:37–00:39 IST, not one of their log rows read; no other Phase 1.5 data exists).** These replace or
complete the text above; where they conflict, A3 wins.

1. **Gates are the prompt's verbatim text** (the section above was replaced by it); the operational definitions
   are below, kept separate.
2. **Extension mechanics (W3c; replaces the last paragraph of R1's "How the extensions are run").** Every W3c run
   is a fresh run from its pretrained init (A1 (a)). A segment ends at an absolute target, `--set steps=<S>` (`steps`
   is not an identity key), so a Spot resume mid-segment still stops at exactly S (`--max_steps_this_segment`, which
   counts steps of one process, is not used). W3c runs are never pruned (`train.rl_pod --keep_state`): every
   boundary keeps weights, `trainer_state.pt` and the GradScaler state, and the boundary checkpoint is copied with its
   sha256 to `~/p15_boundaries/<run>/step_<S>/` on the VM and kept until W8 (R2 rescues start from step 300). A W0
   test kills a run mid-segment and checks it stops at exactly S with rows 1..S identical to an uninterrupted run.
   **Pending the human (asked 00:49; decided in A4):** run each set straight to 1,500 steps and apply R1 at each boundary to the
   logged curves (the saturation step is the same, since R1 only uses data up to S; no stop/restart hazards; the
   steps after saturation test a false "settled"), instead of stopping. R1's power calculation (below) says the cap
   is the likely outcome either way; R9 budgets W3c at the cap.
3. **R1 power, recorded before W3c.** With 8 points 25 steps apart, SE(rise200) ≈ 1.23 σ (σ = per-point seed-mean
   noise). A truly flat arm passes both criteria with probability ≈ 0.85 at σ = 0.005 and ≈ 0.13 at σ = 0.01; so
   R1 will usually run to 1,500. "Settled" at |gaprise200| < 0.010 still allows ≈ 0.06 of drift over 1,200 steps.
   `decide.py` logs σ̂ (the residual sd of each window's line) and the slope's CI (exploratory), and is run on the
   Phase 1 300-step curves before W3c; its output is appended here.
4. **R2 rescue mechanics.** `kl_coef` is an identity key, so a rescue is a new run that loads the boundary
   checkpoint (weights, AdamW, scaler, step 300) with only `kl_coef` changed, keeps the KL reference = the pretrained
   init, and continues the prompt stream at `rl_batch(seed, 301)` (code + CPU test written only if a run collapses).
   Recorded now: clause 2 already holds at step 300 for every cooled arm (B ≈ 0.85 < pass@64 ≈ 0.99 − 0.10), and B
   seed 0's step-300 entropy is 0.0045; clause 3 (zero-advantage > 0.80) is what decides.
5. **R3, LRs of extensions and new task sets.** "Its own best step-300 LR among those already run" is read on the
   main tasks (the only set with several LRs per arm): A 3e-5 (or R3's moved pick), B 1e-5, C 3e-5, D 3e-5, on every
   task set. On X1, C therefore runs at 3e-5 in W3c (re-run anyway under A1); Phase 1's X1 C@1e-5 stays a reported
   table. C's and D's 3e-5 is also the top of their two-point grid; **pending the human:** C and D at 1e-4 × 3 seeds,
   300 steps (≈ 6 T4-h ≈ $1), with R3's Δ rule.
6. **R5 outcomes.** CI inside (−0.02, +0.02) → "equivalent"; CI excludes 0 → "X − B ≠ 0" with sign and CI
   ("non-equivalent" if the CI lies wholly outside the margin); otherwise "not equivalent at ±0.02; |difference| ≤
   max |CI bound|". Seeds 0–2 enter from the W3c re-runs (all on one platform). Recorded now: at n = 6 the half-width
   is 0.82 s, so D − B (Phase 1 s = 0.013) can pass, C − B (s = 0.019, mean −0.023) almost surely cannot.
7. **R7 pooled variance.** s² = s_d² + 2 σ̂²_RL (σ̂²_RL = mean of A's and B's RL-seed variances), df = n − 1. The
   RL-seed-0 member of the RL-seed sd is the Phase 1 run (Kaggle T4); the W3c re-run of the same config is reported
   beside it as the re-execution floor (sd of re-run − Phase 1 step-300 differences over the 21 W3c runs).
8. **G2.** Arms: A, B, C, D at the picks (others reported). "2 × seed sd" = 2 √((s_X² + s_Y²)/2) for each pair.
   Runs whose Phase 1 final weights are gone (Colab: F s0 3e-5, F s1 1e-5, F s1 3e-5) are listed, not replaced.
9. **G3.** Per seed, a* = min(B's, C's step-300 SFT pass1 at their R8 LRs); an arm's forgetting = Δ val_fwe
   interpolated at the first eval step whose pass1 ≥ a* (0 if it starts ≥ a*). "Within noise" = the 95% paired
   t-CI of (gain_B − gain_C) contains 0. Secondary: at matched steps.
10. **G4.** p̃ = (k + 0.5) / 513 (k = problems solved by any of 64 pre-RL samples, i.e. pass@64 × 512); fit
    logit(y) = a + b logit(p̃) over the set's (arm, seed) points; r = y − expit(fit); arm residual = mean of its
    seeds' r; within iff |arm residual| ≤ 1.5 × the arm's seed sd of y. Gated on Set 1; X1 reported. Fail = at
    saturation |B − A| > 0.03 and A outside the band; otherwise "undetermined".
11. **G5.** 95% paired t-CI. If its width is ≥ 0.06, W4 RL (A, C, B) runs once more on seeds 3–5 (the W6 models)
    and is read at n = 6 (no further seeds). Readings as CI rules: plasticity cost iff the CI < 0 and B's OOD
    pre-RL pass@64 > C's; head start only iff the CI's lower bound ≥ 0; otherwise "undecided".
12. **G6 vs the Decision line.** G6 says "Fail → pooled CIs everywhere"; the Decision says "NO-GO if … G6 fails".
    The two disagree; **pending the human.** Until then both readings are reported. Recorded: with 2 df the RL-seed
    sd exceeds 0.02 by chance in ≈ 10–45% of cases at a true sd of 0.010–0.014.
13. **W4 kinds.** The OOD config takes the first two kinds, in the order gcd, base, mod, reverse, dedupe, that R4
    does not discard. Noted: `reverse` reuses sort's "take v -> …" scratchpad (a new selection rule in a familiar
    format).
14. **W5 rule.** Per seed, OLS slope against log₂ k for k ∈ {1, 2, 4, 8} (k = 1 = the W3c re-run's step 300). The
    thesis' prediction holds iff B's forgetting slope > 0 and the (B − A) slope < 0 (one-sided t, df 2, p < 0.05)
    and the 95% CI of A's forgetting slope contains 0.
15. **W6 mediation.** "36 seed-level points" = 6 dose conditions (C 0%, E05, E10, E25, E50, B 100%) × 6 seeds, so
    it needs E05–E50 for seeds 3–5 (12 more branches + RL); **pending the human** (cost in STATUS). Statistic:
    partial Spearman of final pass@1 with dose given pre-RL pass@1, and the same with pre-RL pass@64.
16. **W7.** Harder set = R4's bands on A_S/B_S plus B_S pass@1 ≤ 0.70 on the chosen cell. Sign check: the A − B,
    C − B, D − B point estimates have Track N's sign.
17. **R8.** "1e-4 wins" = the highest seed mean by any margin (then 3e-4 once); a win at 1e-5 is reported as the
    lower edge, nothing added.
18. **W0 smoke "matches".** Same seed and code path as a Phase 1 run: the step-0 eval pass1 within 0.01, step-1
    reward_mean within 0.02 and the steps 1–10 reward_mean mean within 0.03 of the Phase 1 run's (fp16 sampling on
    another GPU host is not bitwise reproducible).
19. **W3b note.** The `seed=1|2` path was first used here; W0.3's test (`RLSeedKnobTest`) passed at ≈ 00:46, after the
    W3b runs started (they started at 00:37–00:39). The test confirms they ran what was intended.

**A4 (2026-12-29 00:50 IST, committed `48132dd`; the human's decisions on A3's open items; state of the data as in A3).**
1. **W3c runs straight to 1,500 steps** (`--set steps=1500`, one continuous run per job, never pruned, every
   300-step checkpoint kept with its optimizer state); R1 is applied at every boundary S ∈ {300, …, 1,500} to the
   logged curves, using only data up to S; the saturation step is the first boundary where R1 says stop (or "not
   saturated at 1,500"). The steps after the saturation step are reported as a check of the "settled" call.
2. **Checkpoints:** the checkpoint repo `vivek008g/cooldown-rl-phase1-ckpts` was made **public** (≈ 00:49) so uploads
   work again; every Phase 1.5 boundary and final checkpoint goes there.
3. **Fleet:** 1 Spot A100 80 GB + 4 Spot T4s; no quota request.
4. **Added runs:** (a) **C and D at RL LR 1e-4 × seeds 0–2, 300 steps** (wave W3a, T4), read with R3's Δ rule
   against C@3e-5 and D@3e-5 (Phase 1; |Δ| > 0.028 moves the pick, with 3e-4 then run once); (b) **E05, E10, E25,
   E50 for seeds 3–5** in W6 (same branch configs as seeds 0–2, config diff = `seed` only), so the dose mediation
   has 6 dose conditions × 6 seeds = 36 points.
5. **G6:** a G6 fail means pooled CIs everywhere and a note in every table; it is **not** a NO-GO by itself.

**Correction (2026-12-29 00:55 IST).** The clock times first written in A1–A4 (01:00–01:40) were guessed, not read from the clock; they are replaced by the commit times above. No content changed.

**A5 (2026-12-29 01:20 IST, before any W2, W4-RL, W6 or W7 step; data seen: the W1 smoke's numbers for rl-s-A-lr3e-5
only — losses, pass@k 0.900 / 0.934, KL 0.047 — and the leak scan's task-data counts, all 0).**
1. **W7 / R6 attempt (i), concretely.** SmolLM2-135M's pre-decay config (`results/phase15/w7/config.yaml`, pinned
   revision `1d4b5389`) trained with `micro_batch_size` 8 × `batch_accumulation_per_replica` 1 × `dp` 64 ×
   `sequence_length` 2,048 = **1,048,576 tokens per step**; Phase 1's Track S used 16 × 16 × 1,024 = 262,144. Our
   Track S keeps sequence length 1,024 (its data and converted model are built for it), so the batch is matched in
   tokens: 16 × 64 × 1,024 = 1,048,576. `accum` is part of a run's identity in `train.pretrain` (a branch may differ
   from its parent only in the schedule), so the **re-warm is re-run at the new batch** too: `s15-stable` (same
   52,428,800 tokens = 50 steps, same 3e-3, from the same converted checkpoint), then `s15-B` (linear decay to 0) and
   `s15-C` (constant 3e-3, 20 snapshots every 25M tokens) over the same 0.5B tokens (≈ 477 steps), `s15-D` = merge of
   s15-C's snapshots. A_S, B_S, C_S, D_S of W7 = the ends of s15-stable, s15-B, s15-C, s15-D; Phase 1's 262k-batch A_S,
   B_S stay reported replicates. R6's divergence clauses apply to s15-C; if it diverges, attempt (ii) applies.
2. **W2 SFT:** 36 runs `p15-w2-n-s<seed>-<arm>-lr<lr>` (A, B, C, D × seeds 0–2 × {1e-5, 3e-5, 1e-4}), 300 steps,
   main tasks, vLLM on the A100 (8% of its memory per run), checkpoints every 100 steps kept; R8's 3e-4 runs are added
   per arm only if R8 says so.
3. **W5:** `updates_per_batch` ∈ {2, 4, 8} × A (at R3's pick) and B (1e-5) × seeds 0–2, 300 batches, on T4s; k = 1 is
   the W3c re-run's step 300 (same config and seed, kept with `keep_every`).

**A3.3 output (2026-12-29 01:26 IST; `decide.py r1` on the Phase 1 300-step curves, logged in decisions.jsonl as
exploratory; no Phase 1.5 RL data existed).** Window = steps 125–300 (8 points).
- Set 1 (main tasks; A 3e-5, B 1e-5, C 3e-5, D 3e-5): **continue**. rise200 A +0.075, B +0.033, C +0.055, D +0.039
  (no arm flat); gaprise200 B−A −0.042, B−C −0.022, B−D −0.006 (settled), C−A −0.020; σ̂ 0.003–0.006.
- Set 2 (X1; A 3e-5, B 1e-5, C 1e-5): **continue**. rise200 A +0.058, B +0.057, C +0.090; gaprise200 B−A −0.001
  (settled), B−C −0.032, C−A +0.032; σ̂ 0.002–0.009.
So at 300 steps every arm is still rising by R1's measure; the per-point seed-mean noise σ̂ ≈ 0.002–0.009 is in the
range A3's power estimate assumed.

**A6 (2026-12-29 01:30 IST; the human: "there is no issue of cost, run all the required runs ... to be more clear
with our numbers and to test our hypothesis in all cases"; state of the data as in A5, plus R1 on Phase 1 curves).**
1. **No money cap.** R9's cap is removed; its estimates are still written to STATUS before each wave (no stop).
2. **Every wave runs in full as designed:** W3c and W4 RL straight to 1,500 steps; W6 RL of seeds 3–5 to Set 1's
   saturation step; W7 Track S RL (A_S, B_S, C_S, D_S × both picks) and its RL-seed replicates (seeds 1, 2 for A_S and
   B_S at their better pick) straight to 1,500 steps, R1 applied at each boundary; W7 SFT as R8.
3. **W4 runs on 6 pretraining seeds from the start** (seeds 0–5; seeds 3–5 are W6's models), decided now so that G5
   is not read conditionally: G5 is evaluated at n = 6 (the n = 3 numbers are reported beside it). This replaces the
   conditional extension of A3.11. R5's rule stands: no seeds are added after a verdict is seen.

**A7 (2026-12-29 01:42 IST; human: "too much time ... use free available colab and kaggle for small runs"; no new
data seen).** The 300-step side runs move to one Kaggle account (`vivekgupta008`, 2 kernels × 2 T4,
`configs/phase15/kaggle_plan.json`) so the 4 Azure T4s go straight to W3c: W3a's C and D at 1e-4 (their 3e-5
comparison runs were Kaggle T4 runs in Phase 1) and W3b's remaining RL-seed replicates (A seed=2, B seed=1 and 2;
the originals were Kaggle T4 runs; A seed=1 already runs on an Azure T4). Every run records where it ran
(`where.json`); R3 and R7 tables report the GPU per run. A kernel still queued at 03:00 IST is deleted and its jobs
return to the Azure queue unchanged.

**A8 (2026-12-29 01:43 IST; human: "also can use runpod with the budget remaining"; balance $4.45).** W6 seed 3's
pretraining (stable 0.8B → B, C, E05, E10, E25, E50, D = merge of C's snapshots; `train.runpod_chain --plan seed
--seed 3 --peak_lr 0.002`) runs on one RunPod RTX 4090, the GPU type of seeds 0–2's pretraining (estimate 3.2 h of
training ≈ $3.2). Seeds 4 and 5 run on the Azure A100 after W1/W2 unless more RunPod credit is added. The GPU of every
pretraining run is recorded; the W6 tables report it per seed.

**A9 (2026-12-29 01:46 IST; human: "be sure you are not running completely unnecessary runs as 4 days is too
much"; state of the data: W3a/W3b step logs exist but no step-300 eval of them was read; W1 smoke and the leak scan
as in A5). The scope is cut to what the gates G2–G6 and the reviewer's points need; A4.4(b) and A6.3 are revoked.**
1. **W3c = Set 1 only: A, B, C × seeds 0–2** on the main tasks. Set 2 (X1) is dropped: by R1 on the Phase 1 curves
   (A3.3) X1's B−A was already settled at step 300 (gaprise200 −0.001); its step-300 tables stay. D is dropped
   from W3c: D−B = −0.002 at step 300 and no gate uses D's saturation; R5's D−B is read at step 300 (6 seeds).
2. **R1 stopping is restored** (replaces A4.1): runs still start with `steps=1500` and keep every 300-step
   checkpoint, but at each boundary S the set's curves up to S are read with `decide.py r1`; if the set is
   saturated, every run of the set is stopped at its step-S checkpoint (the remaining steps are not run), and S is
   the saturation step. A run that is ahead of the others keeps running until the set's decision at S.
3. **W6 = seeds 3–5 with stable → B, C (→ D merge) only** (no E arms: the dose mediation is reported on Phase 1's
   18 seed-level points, as the reviewer's point 2 asks, "report it as mediation"). RL for seeds 3–5: **B and C to
   Set 1's saturation step, D to step 300**; no A runs (R5 uses C−B and D−B only). R5: C−B at the saturation step,
   D−B at step 300, each on 6 seeds.
4. **W4 on 3 seeds** (A6.3 revoked): A, C, B × seeds 0–2, R1 with stopping (cap 1,500); SFT A, C, B × seeds 0–2 at
   each arm's R8 LR. G5 is read at n = 3; an undecidable CI gives CONDITIONAL, as the gate says.
5. **W5 = k = 4 only** (6 runs: A, B × seeds 0–2, 300 batches) against k = 1 (the W3c runs' step 300). Rule
   (replaces A3.14): the thesis' prediction holds iff B's forgetting (Δ val_fwe) at k = 4 exceeds its k = 1 value and
   (B − A)'s pass@1 at k = 4 is below its k = 1 value, on all 3 seeds, while A's forgetting changes by less than B's.
6. **W7 RL: each arm at one LR** (A_S 3e-5, B_S/C_S/D_S 1e-5, the Track N picks), plus RL seeds 1, 2 for A_S and B_S
   at those LRs; R1 with stopping (cap 1,500). SFT as before.
7. Unchanged: W1 (all 86 finals; G2), W2 (36 SFT runs; G3), W3a/W3b (R3, G6), C/D edge checks (they set C's LR).
   **A8 not carried out (01:50):** every RTX 4090 on RunPod was out of capacity and $4.45 buys ≈ 2 h of a secure
   A100, less than seed 3 needs; with A9, W6 pretraining is ≈ 1.2B tokens per seed and runs on the Azure A100.

**A10 (2026-12-29 01:56 IST; human: run the queued Kaggle T4 runs one by one on RunPod, the rest on Kaggle when it
starts).** RunPod had no T4-class GPU in stock (every A4000–4090/L4/L40 unavailable; only A100/H100 at ≥ $2.09/h,
≈ 2 h for the $4.45 left), so the 9 side runs go **one by one to the Azure A100**, the GPU type RunPod would have
rented, at no cost. Justification, from W3b's hardware replicates (read 01:52, the first W3b data seen): seed-0 A@3e-5
and B@1e-5 on the A100 start from the identical step-0 eval (0.229, 0.712) and end within +0.001 / −0.003 of their
Phase 1 T4 runs at step 300, far inside R7's 0.03. The two Kaggle kernels were deleted while still QUEUED (no outputs)
because a running kernel cannot drop jobs another lane has done. Order on the A100: C at 1e-4 × 3 (they set C's W3c
LR) → W1 → D at 1e-4 × 3 and the 3 RL-seed replicates → W4 calibration → W2. The GPU of each run is recorded; R3 and
R7 tables report it.

**A11 (2026-12-29 01:58 IST; human: "use colab t4").** Two Colab T4 lanes (the human's own account and Abhinav
Raj's, the collaborator approved for this project in Phase 1; one lane each) take 6 of the side runs, on the GPU
type of their Phase 1 originals: `p15a` = A seed=2, B seed=1, D s0 at 1e-4; `p15b` = B seed=2, D s1 and s2 at 1e-4
(`colab/lanes/p15a.json`, `p15b.json`, pinned at `a4f4aac`). Their jobs are held from the Azure queue; a job a lane
has not started when it dies returns to the A100. C at 1e-4 × 3 stays first on the A100 (it sets C's W3c LR).
**R3 for A (applied 01:58, decisions.jsonl):** seed mean pass@1 at step 300: 1e-4 0.686 vs 3e-5 0.776, Δ = −0.090
(< −0.028, every seed lower) → A keeps 3e-5, which is now an interior pick; no 3e-4 run.

**A12 (2026-12-29 02:05 IST).** W5's six k = 4 runs (`configs/phase15/jobs/40_w5.json`) first go to a Colab T4 lane
run by the human (`p15d`); a run's forgetting is measured on the lane right after it ends, with W1's settings (paired
losses of init vs final on val_mix, val_fwe, tasks; 32 × 16 × 1,024 tokens, seed 4242; 512 task examples) and returned
as `loss.json`. The val_fwe shard is published in the (public) checkpoint repo at `data/N/val_fwe/` (sha256 checked
against the Stage 1 manifest). W5 runs the lane does not reach run on the Azure T4s with the same code. GPU recorded.

**A13 (2026-12-29 02:06 IST; dependency audit, no new data seen).**
1. **W5's k = 1 point** (replaces "the W3c runs' step 300" in A5.3 and A9.5): the Phase 1 finals of A@3e-5 and
   B@1e-5, seeds 0–2 (same config and seed, 300 steps, k = 1), whose forgetting W1 measures with the same settings
   as W5's on-run measurement. The W3c runs' step-300 checkpoints are a cross-check, measured later.
2. **W7's RL LRs** (corrects A9.6): each Track S arm at its Track N arm's pick under R3 — A_S 3e-5, B_S 1e-5, C_S and
   D_S at C's and D's R3 outcomes (3e-5 unless their 1e-4 edge checks move them). W7 RL starts only after both.
3. **Order of dependent work** (enforced by what is queued when): W3c C waits for C's edge check; the R1 watcher for
   W3c starts once A, B, C are all queued; W4 RL waits for W4's calibration, R4 freeze and C's LR; W4 SFT waits for
   W2's R8 picks; W6 RL waits for W6 pretraining, Set 1's saturation step (R1) and D's edge check; W7 RL waits for
   W7 pretraining, measurement, the harder Track S calibration and A13.2.

**A14 (2026-12-29 02:41 IST; free Azure ML low-priority quota, 24 vCPUs in southcentralus).** Six lanes on an Azure ML
low-priority cluster of Standard_NC4as_T4_v3 nodes (the GPU of the Azure T4 VMs; driver 550 with CUDA 13 forward
compatibility from the official nvidia/cuda:13.0.0 image, probed 02:38: torch 2.14.0+cu130, Python 3.12.3; software
= every lane's) run `tools/colab_rl.py` via `tools/p15_aml_lane.py`: aml1/aml2 C at 1e-4 seeds 1, 2 (R3 for C);
aml3/aml4 W3c A seeds 1, 2 (same GPU type as the rest of Set 1); aml5/aml6 W5 seeds 1, 2 (A then B). Logs and every
300-step checkpoint are synced to workspace storage every 5 minutes; a preempted job resumes from its newest synced
checkpoint. The jobs are held from the Azure queue; the GPU of every run is recorded.

**A15 (2026-12-29 04:49 IST; the human: "use all available GPUs properly for maximum parallelization").** W2's 36 SFT runs
run on one Kaggle account (2 kernels × 2 T4, `configs/phase15/kaggle_plan_w2.json`; `tools/p15_two_lanes.py` →
`tools/colab_rl.py` → the same `sft.sft` call and data as `tools/p15_sft_job.py`; T4 is also the RL runs' GPU), so
the A100 goes from W1 and W4's calibration to W7 and W6 pretraining. Runs a kernel does not finish, or a kernel still
queued at 06:30 IST, return to the A100 queue unchanged. GPU recorded per run.

**A16 (2026-12-29 06:11 IST; scheduling only, no analysis change).** (1) W7: the converted SmolLM2 checkpoint at step 0
carries Phase 1's accum (16); it is re-stamped to the job's 64 (SmolLM2's real batch, A5) exactly as Phase 1 re-stamps
its data_id: only at step 0, which has trained on none of our batches (`restamp_accum_step0`, tested). (2) The A100
time-shares one GPU between processes, and vLLM decode is latency-bound: with six jobs, D@1e-4 seed 1 ran at 124 s/step
(≈5 s alone) and W6 pretraining at 35k tokens/s (Phase 1: 169k). So D@1e-4 seed 1 moves to a T4 (same GPU as seeds 0, 2
and Phase 1's D@3e-5), W6's three seeds run one after another (a finished seed's large files leave the VM only once the
Hub holds them with the same sha256; Track N data checked against Phase 1's data_id), and W1's three parts pause behind
W6/W7 pretraining (W1 is measurement: nothing computed waits on it; W6 is the longest chain, pretraining → RL on T4s →
R5). W1 keeps every finished item and resumes unchanged. (3) R3 for D: with seeds 0 and 2 in (0.765, 0.741 vs 3e-5's
mean 0.842), 1e-4 cannot win for any seed-1 value; downstream D arms (W6, W7) use 3e-5; the formal R3 runs when seed 1
lands.

**A17 (2026-12-29 06:17 IST; data seen: W4's R4 calibration of seed-0 A, C, B on all five OOD kinds; no W4 RL or SFT
step run; methods review by a second model).** R4 discards all five kinds (A's pass@64 ≤ 0.06 at every size; pass@1 ≤
0.008 everywhere; 50–70% of A's and B's samples reach 256 tokens without the marker). Sizes are already at the
generator minimum, so the early-signal fallback cannot run. (1) W4 RL is not run. G5 is reported as **not evaluable at
81M** (no GRPO reward signal: ≈ 1% of groups of 8 would hold a correct sample), not "undecided"; the Decision's
CONDITIONAL clause does not apply, since more seeds cannot create signal. The OOD test moves to Phase 2, its prompt
format (including any few-shot) pre-registered before calibration. (2) No post-hoc fallback (few-shot, smaller sizes,
more tokens, lower bands) is run. (3) W4 SFT runs as planned (A, C, B × seeds 0–2 at each arm's R8 LR, queued when W2's
R8 picks are in) on gcd + base, the first two kinds in order, each at the smallest size whose test split yields 256
distinct problems (gcd 2, base 4; base at 2/3 digits has 13/129), config written by `tools/p15_w4_sft_config.py`
(`configs/phase15/task_config_ood_sft.json`). (4) The calibration table (pass@64 with binomial CIs, chance baselines for
the small-integer kinds, max_len_frac) is reported as exploratory, seed 0 only; C ≥ B > A there is described, not
interpreted as plasticity. The four-way table's RL × OOD cell reads "not run (R4)".

**A18 (2026-12-29 08:51 IST; data seen: W2's 36 runs and G3; W1's RL KL, partial; methods review by a second model).**
G3 fails (logged 08:47); the Decision's NO-GO for scaling stands and nothing below can change it. The reading is "no
excess forgetting", not "cooldown protects": at matched accuracy B's forgetting is read earlier because B starts near
a* (0.71 vs C's 0.35); at matched steps B − C = +0.00003 ± 0.00035. The gate's named check is done: SFT's KL ≈ RL's at
the picks (B 0.0025 vs 0.001–0.002; A 0.022 vs 0.017–0.023), so SFT here is not the larger off-policy move the premise
assumes. Reason-finding, all **exploratory**: (1) SFT B and C × seeds 0–2 at 3e-4, 300 steps (6 T4 runs, wave
`w2x`, after A's R8 3e-4 runs); (2) analysis only: RL ‖Δθ‖ at the picks from W1's checkpoints (CPU), the SFT-vs-RL
KL/‖Δθ‖ table, B − C Δ val_fwe at matched steps per LR and at matched ‖Δθ‖ (interpolated on the 25-step grid); (3) G3's
statistics on W4's OOD SFT runs. Reading, fixed now: "needs larger moves" iff at 3e-4 the matched-step B − C > 2 ×
paired-seed sd and exceeds its 1e-4 value; if B's or C's 3e-4 pass1 ends below its step 0, "undetermined (LR too
high)"; otherwise "not reproduced at 81M up to the largest ‖Δθ‖ reached". No other wave changes.

**A19 (2026-12-29 11:58 IST; engineering fault, no analysis change).** W6 seed 4's stable run was stopped by stability
clause 2 at step 62 ("loss 6.52 > 1.5 × running min 4.01"). Cause: the A100 rebooted at ≈ 11:49 before the run's first
checkpoint (its first attempt had reached step 535, loss 4.01); the restart began afresh (identical: same step-0
eval, 10.9548), but `train.pretrain` appended to the lost attempt's `train_log.csv`, so the clause compared the
new run's step-62 warm-up loss with the old attempt's step-533 minimum. Not an instability: on its own rows step 62's
loss is ≤ 1.04 × its running minimum. Fix: a fresh start moves an earlier attempt's `train_log.csv`/`eval.jsonl` aside
(`*.discarded-<k>`, tested); seed 4's folder was split the same way by hand (lost attempt → `*.discarded-1`) and the
run resumes from its own step-63 checkpoint. The clauses are unchanged and are evaluated on the run's own rows.

**A20 (2026-12-29 12:19 IST; data seen: W7's R4 calibration of A_S, B_S; no W7 RL or SFT step run; methods review by a
second model).** R4 picks add 1, sub 1, sort 2, all with B_S pass@1 > 0.70: A3.16's check fails; as in X1, the harder
set is stopped, not substituted. Sort 6 (cap applied before choosing) is rejected: B_S 0.69 / 1.00 is X1's ceiling
regime and matches main sort 7. **Post-hoc:** W7 RL and SFT use the frozen main Track S config (add 3, sub 2, sort 7);
RL: A_S, B_S, C_S, D_S at A13.2's LRs (3e-5, 1e-5, 3e-5, 3e-5), RL seed 0, R1 with stopping (cap 1,500); RL seeds
1–2 dropped (A_S vs B_S start ≈ 0.6–0.8 apart; G6's RL-seed sd < 0.004). Signs (step 300 and saturation) count only
if |X − B| > 2 × W3b's larger RL-seed sd (0.0032), else "within noise". The calibration is exploratory. Also R2 for
W3c was applied after the runs (the watcher logged only R1): mechanical on the logs, no rescue triggered either way.
**Needs the human's review** (STATUS): the main-config choice and the dropped RL seeds can be reversed.

**A21 (2026-12-29 15:04 IST; data seen: none, an operations incident; no rule or analysis changed).** After the A100's
spot reboot (about 14:05), W6 seed 4's chain resumed n-s4-stable from its step-4276 checkpoint. Its stability watch
then crashed on a log row it read while the trainer was still writing it. The trainer was left running, and the
requeued job started a second trainer on the same folder. Both ran from the same checkpoint for about 40 minutes.
The extra one was stopped by SIGTERM (clean checkpoint at step 5237). The surviving trainer's own later checkpoints
replace it, and the run continues along one trajectory. train_log.csv holds about two rows per step for steps
4277–5237. The readers drop cut-off rows and take medians or final values, and the stability clauses are judged per
row, so no number changes. Fix (abe0a0e, tested): the watch skips a cut-off row; a chain that dies stops its trainer;
one trainer per run folder (a lock the next chain waits on).

**A22 (2026-12-29 15:10 IST; data seen: none from W7 SFT; W7 RL A_S/B_S partway, not read).** W7's SFT forgetting sets.
Track S has no separate val_fwe split (Phase 1 measured Track S on val_mix only). W7 SFT reports loss on Track S's
full val_mix (4 shards: FineWeb-Edu dedup, Cosmopedia v2, FineMath 4+, tasks). Its val_fwe analogue is the
FineWeb-Edu shard alone (`smollm_fwe_dedup_000.bin`), because Track N's val_fwe is its web text without the task data.
Both shards are sha256-checked against the committed `results/stage1/S-manifest-final.json`. They are copied to the
public checkpoint repo (`data/S/val_mix/`) so T4s can read them. R8 as written: B_S at {1e-5, 3e-5, 1e-4}, 300 steps,
RL seed 0, pick = best pass1 at step 300 (3e-4 added once if 1e-4 wins). A_S runs at B_S's pick. The SFT-vs-RL contrast
uses W7's RL runs (A20). Exploratory, like the rest of W7 after A20.

**A23 (2026-12-29 18:22 IST; scheduling and W7 step 2 only; no rule or analysis changed).** (1) W6 seed 4's RL notebook
waited in Kaggle's queue while three Azure T4 VMs were idle, so it was withdrawn before it started. B, C and D then ran
on those VMs (started 18:19), as seed 3's did. Seed 5 does the same: B and C on the VM queue, D (300 steps) on an
Azure ML T4 lane. All are the same jobs on the same T4 GPU type. (2) W7 C_S and D_S RL run on Azure ML T4 lanes, like
A_S and B_S (no VM was free at their release). (3) W7 step 2 (`tools/p15_w7_measure.py`, A100, after W6 pretraining):
pre-RL pass@k of A_S, B_S, C_S, D_S on the frozen main Track S config (W6's procedure). Also analysis.measure.run on
the four models with W6's settings plus Phase 1's interpolations (A:B, C:B), Track S's marker and task config, and
Track S's val_mix. (4) The laptop that runs the queue rebooted at about 18:07. Nothing on the VMs was lost; seed 4's
start moved from about 17:00 to 18:19.

**A24 (2026-12-29 18:51 IST; the human, answering A20's open question: "Restore them"; no W7 RL result read).**
W7's RL-seed replicates are restored as the prompt designed them: RL seeds 1 and 2 for A_S (3e-5) and B_S (1e-5), on
the main Track S config (A20), 1,500 steps with keep_every 300, R1 read post hoc as for the seed-0 runs
(`configs/phase15/jobs/58_w7_rlseeds.json`). They run only on capacity no other job needs: B_S's two on one Kaggle
T4 × 2 notebook, A_S seed 1 on a free Azure ML T4 node, and A_S seed 2 on Azure ML once W6 seed 5's lanes are
submitted. A notebook still queued at 23:30 goes back to the Azure queue. With the replicates in, A20's noise rule uses
Track S's own RL-seed sd: |X − B| > 2 × max(sd_A_S, sd_B_S) over RL seeds {0, 1, 2}, in place of Track N's 0.0032.
The W7 table is written first with RL seed 0 and updated when the replicates end (about 03:00–05:00).

**A25 (2026-12-29 20:23 IST; scheduling only, no rule or analysis changed).** (1) W1's three A100 parts were unbalanced:
part 1 had 16 items left with 4 trace items (about 70 min each), about 7 h, against about 4 h for parts 0 and 2. A
fourth A100 job (`p15-w1-part3`) takes part 1's remaining items from the end. Part 1 is restarted after its current
item with code that skips an item another W1 part has measured. Same plan, settings and GPU; G2 counts an item measured
twice once (the first folder). (2) The Kaggle notebook for W7's B_S RL-seed replicates was still queued after 1 h 20
min, so it was withdrawn before it started. Both runs went to Azure ML lanes (aml30, aml31), where runs resume after
evictions. A24's "capacity no other job needs" still holds: they queue behind W6 seed 5's lanes.

**A26 (2026-12-29 23:06 IST; scheduling only; the human: "use all available gpus properly with max parallelization").**
(1) W6 seed 5's pre-RL measurements move from Azure ML lane aml35 (still queued, about 5 T4-hours as one lane) to the
two Azure T4 VMs that W6 seed 4's B and C free at about 23:20. They are split in two (A+B, C+D;
`configs/phase15/jobs/59_w6_prerl_s5.json`), with the same tool and settings (`tools/colab_prerl.py` passk + measure
with micro-batch 2, through `tools/p15_prerl_job.py`). aml35 is cancelled before it starts. (2) While W1 (gate G2)
runs its last Hessian-trace items, the W7 measurement process on the A100 is paused (SIGSTOP) and resumed when no W1
part is left. No result depends on the order.

**A27 (2026-12-30 03:15 IST; the human: "use all available gpus properly with max parallelization possible logically";
restores A4.4(b), the human's own addition, on capacity no other job needs, as A24 did for W7's replicates; no
result of these runs exists yet).** A6.3 dropped W6's E arms for time and reported the dose mediation on Phase 1's 18
points; that entry stays in `decisions.jsonl` as logged. With W6's RL done, three T4 VMs and two Azure ML nodes idle
and the A100 at about 30% use (W7's measurement), A4.4(b) runs now:
1. **Pretraining:** E05, E10, E25, E50 for seeds 3, 4, 5 (12 branches from each seed's stable run, Phase 1's configs
   `configs/stage3/arms_seed{3,4,5}.json`, config diff against seed 0 = `seed` only), on the A100 next to W7's
   measurement, one job per seed (`tools/p15_pretrain_job.py --plan arms`), every branch pushed to the checkpoint
   repo; 0 non-finite expected.
2. **Pre-RL pass@64** of the 12 new models: `tools/colab_prerl.py passk` (512 problems × 64 samples), the same
   tool and settings as every other model, on a T4; weights are each run's final `ckpt.pt` from the checkpoint repo
   (fp32) instead of a Kaggle fp16 export (there is none for these runs).
3. **RL, 300 steps, at both of Phase 1's mediation LRs (3e-5 and 1e-5)**, on T4s (Azure VMs and Azure ML): E05–E50 ×
   seeds 3–5 × 2 LRs (24 runs, init from the same `ckpt.pt`), plus B at 3e-5 and C at 1e-5 for seeds 3–5 (6 runs;
   W6 ran B at 1e-5 and C at 3e-5, whose step-300 evals are the other two points). No R1 extension: the mediation
   reads step 300, as Phase 1's 18 points do.
4. **Analysis:** A3.15's statistic, unchanged (partial Spearman of final pass@1 at step 300 with the cooldown
   fraction, given step-0 pass@1, and given pre-RL pass@64), on 6 doses × 6 seeds = 36 points per LR, logged once
   as "Mediation 36 (A3.15/A27)" when all 30 runs are in. No gate reads it; the verdict does not change with it.
   Seeds 3–5's points come from Azure hardware, seeds 0–2's from Phase 1's (G6: hardware differences ≤ 0.003).
   *Scheduling note (2026-12-30 03:39 IST; no rule changed).* Three trainers next to W7's measurement do not fit in
   the A100's 80 GB (CUDA OOM at 03:36, before any training step of seed 5). Seeds 3 and 4 train now; seed 5's job
   waits until W7's measurement has finished, then runs with the same settings. Its failed starts trained nothing
   (no checkpoint was written).
   *Correction (2026-12-30 04:00 IST; no content changed).* A27 names A6.3 as the amendment that dropped W6's E arms; it
   was **A9.3** (A9, the human: "4 days is too much"; A9 also revoked A4.4(b) and A6.3, which was W4 on 6 seeds). A27
   restores A4.4(b) only; A9's other cuts stand. The added runs end within about 2 h of the runs already going (W7's
   replicates).

**A28 (2026-12-30 04:07 IST; the human: "do other gpu runs that are necessary to be sure of the conclusion ... it may also
be the case that the conclusion ... is wrong"; data seen: W2, w2x (A18 probe), W1 seeds 0–2; nothing of the runs
below).** Two **exploratory** robustness checks of the claims the verdict leans on. Neither is a gate; G3 stays as
logged (08:47) and the Decision's NO-GO is not re-decided by them; the report states their result beside it.
1. **SFT on seeds 3–5 (wave `w2y`):** B and C × seeds 3–5 × SFT LR {3e-5, 1e-4, 3e-4}, 300 steps, W2/w2x's exact
   recipe and code path (`tools/p15_sft_job.py`, `keep_every=0 keep_checkpoints=1`, Azure T4s): 18 runs. With W2 and
   w2x this gives 6 seeds at each LR. Statistics per LR, on the 6 seeds (paired by seed): B − C Δ val_fwe (i) at
   matched steps (300), (ii) at G3's matched accuracy (a* = min of B's and C's pass@1 at 300), (iii) at matched update
   norm ‖Δθ‖ (linear on the eval grid, at the smaller of the two arms' step-300 norms); mean, sd, paired t (df 5),
   95% CI, sign count; and the gain B − C. **Reading, fixed now:** at an LR, "B forgets more than C" iff the 95% CI of
   (i) is above 0 on 6 seeds; "no difference shown" otherwise. If it holds at 1e-4 or 3e-4 but not at 3e-5, the report
   says: the published direction (cooldown → more forgetting) appears at larger SFT moves at 81M; G3's NO-GO rests on
   the R8-picked LR and on G3's matched-accuracy read.
2. **RL forgetting at matched RL LR on seeds 3–5 (wave `w1b`):** W1's measurement (`tools/p15_w1.py`: paired
   val_fwe / val_mix loss of π_0 vs the step-300 RL checkpoint, pass@64, KL) for B and C at RL LR 3e-5 and 1e-5 and D
   at 3e-5, seeds 3–5 (15 items; the step-300 checkpoints of W6's and A27's runs), on the A100 as W1 was. With W1's
   seeds 0–2 this gives B − C Δ val_fwe at matched RL LR on 6 seeds (paired t, 95% CI, signs), same reading as (1).
3. A script, `analysis/phase15/robust.py`, computes both from the logs (the A18 probe's numbers, computed inline
   on 2026-12-29, are recomputed by it on seeds 0–2 as a check).

**A29 (2026-12-30 04:14 IST; an independent methods review by a second model, 04:20; data seen: seeds 0–2 only (W2,
w2x, W1); no seeds 3–5 SFT or W1b result exists yet).** The review's points, adopted before seeds 3–5's data:
(a) G3's matched-accuracy read favours B by construction (a* is C's own step-300 value, B crosses it about half-way);
(b) at the same LR B moves less (‖Δθ‖ 3.1 vs 4.0 at 3e-5), so matched steps is not a matched move; (c) "mean > 2 sd"
is an effect-size bar (d > 2) that more seeds cannot pass for a real d ≈ 1.5. So, for A28 and everything after it
(all **exploratory**; G3 stays as logged; the Decision is not re-read):
1. **Primary statistic** for "does B forget more than C under SFT": B − C Δ val_fwe at **matched update norm**: per
   seed and LR, ‖Δθ‖* = min of the two arms' step-300 ‖Δθ‖; each arm's Δ val_fwe linear in ‖Δθ‖ on its 25-step eval
   grid, read at ‖Δθ‖*. **Test:** per LR, paired one-sided t (H1: B − C > 0), df n − 1, **Holm** over the LRs
   {3e-5, 1e-4, 3e-4} (n = 6 each once w2y is in); a joint test of all seed × LR pairs (one-sided sign test). Reading:
   "B forgets more than C per unit move at LR x" iff Holm-adjusted p < 0.05 there. Reported beside it, unchanged:
   matched steps (A28's reading), G3's matched accuracy, the 2-sd rule, Δ val_fwe / ‖Δθ‖², and the absolute post-SFT
   val_fwe of B and C (B starts ≈ 0.165 nats below C). A seed whose step-300 pass1 is not above its step 0 by > 0.02
   is flagged "LR too high" at that LR (A18's clause).
2. **RL, matched move:** B − C Δ val_fwe at B's RL ‖Δθ‖ (C interpolated between its 1e-5 and 3e-5 finals' (‖Δθ‖, Δ
   val_fwe)), from W1 (seeds 0–2) and W1b (seeds 3–5), same test at RL LR 3e-5.
3. **Extra runs (exploratory):** RL B at 1e-4, seeds 0–2, 300 steps (Colab T4s; W3a ran C at 1e-4), then W1's
   measurement of B@1e-4 and C@1e-4 finals; SFT B and C at 2e-4, seeds 0–2 (a large move where B still learns; Kaggle).
4. **Mediation:** add a seed-stratified version (dose vs final pass@1 within each seed, given pre-RL pass@1;
   within-seed permutation of dose, 10,000 draws), because pre-RL pass@64 is at its ceiling (≥ 0.98) for every dose ≥
   5%, so conditioning on it cannot absorb dose, and the 6 points per seed are not independent.
5. **Wording:** the report says "not shown by the pre-registered statistic" where it said "not reproduced", and states
   the review's other caveats (G2 holds only at the picks; G4's slope means the arms converge; A18.3's OOD test cannot
   detect an effect this size; R5's C − B bound 0.018 is close to the ±0.02 margin; W5 compares A at 3e-5 with B at
   1e-5).
   *Scheduling note (2026-12-30 04:35 IST; no rule changed).* To end A27 by about 11:00, W7's measurement (Track S
   Hessian/entropy; models A_S and B_S done, C_S in progress, D_S and the interpolation left) is stopped to free the
   A100 for seed 5's E-arm pretraining; its finished per-model files are kept and it resumes, same settings, when the
   A100 has room. No result depends on the order.

**A30 (2026-12-30 04:39 IST; the methods review's item 3; data seen: as A29; no probe result exists).** **Exploratory**
mechanism probe, loss-only (`tools/p15_probe.py`, A100): seeds 0–2, the RL 3e-5 updates dB and dC (step-300 finals
minus their inits). Moves: B + t·dC and C + t·dB (t ∈ {0.5, 1, 2}), each along its own update (t ∈ {1, 2}), and B + r,
C + r (one Gaussian direction per seed, norm (|dB| + |dC|)/2). val_fwe on W1's tokens. **Reading, fixed now:** per t,
R = ΔL(B + t·dC) / ΔL(C + t·dB) and R_r = ΔL(B + r) / ΔL(C + r); "B is more fragile along task directions" iff R ≥ 1.5
on every seed at t = 1 and t = 2; "no difference" iff 0.67 < R < 1.5 on every seed; otherwise "mixed".

**A31 (2026-12-30 04:56 IST; the methods review: W5 compares A at RL LR 3e-5 with B at 1e-5; data seen: W5 as logged; no
run below exists).** **Exploratory:** RL B at 3e-5 with k = 4 updates per batch, seeds 0–2, 300 steps, W5's recipe
(`updates_per_batch=4`, W1's loss measurement on the lane), Kaggle and Colab T4s. With W5's A at 3e-5 (k = 4) and
Phase 1's A and B at 3e-5 (k = 1, W1's losses) this gives the k = 1 → k = 4 rise in forgetting of A and B **at the same
RL LR**. Reading (A5.5's, at matched LR): "the thesis' prediction holds at matched LR" iff on all 3 seeds B's Δ val_fwe
rises from k = 1 to k = 4 by more than A's does. W5 as logged is unchanged.
   *Scheduling note (2026-12-30 05:19 IST; no rule changed).* The A100 is shared by three pretraining runs and W1b/A30, so
   the last E branches land about 08:50–09:20. Their RL runs (E50 of seeds 3–5, E25 of seed 5) may run on the A100 as
   well as on T4s, whichever is free first (G6: hardware difference ≤ 0.003); each run's GPU is in its config/log.
   *Engineering note (2026-12-30 11:40 IST; no rule changed).* Seed 5 E05's pre-RL pass@64 job failed (rc 1: its VM was
   deallocated during the weights download at 06:36 and the restarted job read the truncated file). It is re-run
   unchanged as `p15-w6-prerl-s5-E05-r2` (fresh download); the failed record is kept in
   `results/stage3/passk-colab/_failed/`.

**A32 (2026-12-30 12:16 IST; the human: "use all available gpus"; data seen: A28–A31 as logged; nothing of the runs below).**
**Exploratory** checks of the new reading ("the cooled-down model forgets more per unit of parameter movement"); no gate,
nothing re-decided.
1. **Second model family (Track S, SmolLM2-135M at its real batch; one pretraining seed):** SFT B_S and C_S at SFT LR
   {1e-5, 3e-5, 1e-4} × SFT seed {0, 1, 2} (`--set seed=k`: example order and init RNG), W7's recipe and code path
   (`tools/p15_sft_job.py --track S`). New: C_S seed 0 (3 runs, T4 like B_S seed 0) and B_S, C_S seeds 1–2 (12 runs,
   A100; each B/C pair on one GPU type). Statistic: B_S − C_S Δ val_fwe (Track S's FineWeb-Edu shard) at matched update
   norm, paired by SFT seed, one-sided t, Holm over the 3 LRs; Δ val_mix beside it. Reading: "B_S forgets more than
   C_S per unit move at LR x" iff Holm p < 0.05 — within one pretraining seed, so it says nothing about seed-to-seed
   variation.
2. **RL at a directly matched move (Track N, 6 seeds):** C at RL LR 2.6e-5 (the median over seeds of the LR at which
   C's step-300 update norm equals B@3e-5's, linear between C's logged 1e-5 and 3e-5 norms: per-seed 2.45–2.74e-5),
   300 steps, Azure ML T4 lanes with W1's loss measurement on the lane. Statistic: B@3e-5 − C@2.6e-5 Δ val_fwe, paired
   by seed, one-sided t, both arms' norms reported. Reading: "B forgets more than C at a matched RL move" iff p < 0.05.
3. **SFT at 2e-4 on seeds 3–5** (Kaggle; w2x's recipe), so 2e-4 has 6 seeds; reported beside the Holm family.
4. **A30's probe on seeds 3–5** (A100; RL 3e-5 finals of W6/A27), so the probe has 6 seeds; same reading, on 6 seeds.
5. **SFT-seed replicate on Track N** (Colab, if a GPU is available): B and C at 1e-4, pretraining seed 0, SFT seed 1:
   the SFT-seed spread of the matched-norm statistic beside the pretraining-seed spread.
   *A32.5 widened (2026-12-30 12:18 IST, before any of its runs): the SFT-seed replicate runs B and C at 1e-4 with SFT
   seed 1 on pretraining seeds 0, 1, 2 (6 runs, Kaggle) instead of seed 0 only on Colab.*
   *Scheduling note (2026-12-30 12:20 IST).* Kaggle refused both A32 kernels: the account's weekly GPU quota (30 h) is used
   up. A32.3 and A32.5's runs go to the Azure T4 VMs instead (three of A32.5's to a Colab lane if a GPU is available),
   same recipe.
   *Engineering note (2026-12-30 14:36 IST, before any rerun below; data seen: no Track S SFT-seed-2 result was read).*
   Five of A32.1's SFT-seed-2 runs (B_S 1e-5, 3e-5, 1e-4; C_S 3e-5, 1e-4) failed three times on the A100 with "No
   space left on device", and the A100 cannot be restarted (Spot: OverconstrainedZonalAllocationRequest). All six
   SFT-seed-2 runs move to the Azure T4 VMs (vLLM memory fraction back to the T4 default; it sets the inference engine's
   memory, not training), so each B/C pair still shares one GPU type. C_S 1e-5 SFT-seed 2, which had finished on the
   A100, runs again on a T4; its A100 copy is kept in `results/phase15_gpu_check/w7/` and reported only as a GPU-type
   difference, never in the statistic.

**A33 (2026-12-30 15:41 IST; the human: "use all available gpus - azure, kaggle and collab"; data seen: A28–A32.4 as
logged or printed by `analysis/phase15/robust.py`; no result of the runs below exists).** **Exploratory**: does the RL
result of A32.2 ("B forgets more than C at a matched RL move", one move size) hold at a smaller and a larger RL move? No
gate, nothing re-decided. Kaggle (weekly quota used up) and Colab (usage limits at 12:20) are not counted on.
1. **Small RL move (6 seeds):** C at RL LR 7e-6, 300 steps, Azure ML T4 lanes with W1's measurement on the lane (A32.2's
   path). 7e-6 is the median over seeds of the LR at which C's step-300 update norm equals B@1e-5's, from a power law
   through C's logged 1e-5 and 3e-5 norms (per seed 6.3–7.2e-6). Statistic (primary): B@1e-5 − C@7e-6 Δ val_fwe,
   paired by seed, one-sided t; both arms' norms reported. Beside it: B − C at B's step-300 norm with C linear in norm
   between its 7e-6 and 1e-5 finals (extrapolation flagged). Reading: "B forgets more than C at a matched small RL
   move" iff the primary p < 0.05.
2. **Large RL move (seeds 3–5 added, so 6 seeds):** B and C at RL LR 1e-4, 300 steps, Azure T4 VMs (`train.rl_pod`),
   measured afterwards by W1's measurement (job `p15-w1c-a33`, plan `configs/phase15/w1c_plan_a33.json`, T4, vLLM
   share 0.5 because the GPU is not shared). Statistics: matched-LR B − C at 1e-4 (6 seeds), and B − C at B's step-300
   norm with C linear in norm between its 3e-5 and 1e-4 finals; paired one-sided t each. A18's clause applies: seeds
   where an arm gained no RL accuracy are flagged and the statistic is also given without them. Reading as A29's RL rows.
   *Engineering note (2026-12-30 15:45 IST, before any A33 result): A33.2's measurement runs as six one-item jobs
   `p15-w1c-a33-p0`…`p5` (`--part k --parts 6` of the same plan), each released when its final is on the Hub, so
   the six measurements do not wait for each other. Colab was tried at 15:45 for seed 5 (both accounts: "Cannot connect to
   GPU backend", usage limits): seed 5 stays on the VMs.*
