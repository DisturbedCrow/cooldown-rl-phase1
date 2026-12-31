# Phase 1.6 status

Updated: 2027-01-01 02:19 IST. Prompt: `claude-code-prompt-phase16.md`. Pre-registration: `configs/phase16/PREREG.md` (R10–R14,
P1.0–P1.6, P2.1–P2.3, P3.0–P3.4; written 04:31–04:42 before any Phase 1.6 GPU step). Queue: `tools/p16_dispatch.py`
(jobs in `configs/phase16/jobs/`, state in `runs/dispatch16/`). Decision log: `results/phase16/decisions.jsonl`.

## Needs human decision: second GPU for the 1.7B matrix? (P2.3, 02:19; Part 2 stops here)

From Part 2's measured rates ([COST.md](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/analysis/phase16/COST.md), `analysis/phase16/cost.py`; A100 at $0.970/h):

| matrix | A100-h | $ | wall, one A100 | wall, two GPUs |
| --- | --- | --- | --- | --- |
| 1.7B | ≈ 323 (+ lm-eval, pending, small) | ≈ 313 | ≈ 13.4 days | ≈ 6.7 days |
| 360M | ≈ 93 (+ lm-eval) | ≈ 90 | ≈ 3.9 days | ≈ 1.9 days |

Largest item: branches B and C to 2B tokens (1.7B: 158 A100-h at 7,024 tok/s — a lower bound on the rate, measured
at micro-batch 1; a clean re-measure at larger micro-batches is queued for when the A100 is free). GRPO k = 4 assumes
training time linear in k; only final evaluations are priced (in-run evals every 25 steps would add more).

What the smokes say about one A100 (R12):
1. **1.7B GRPO with GSM8K-style prompts does not pass R12 on one A100:** it runs only at vLLM 0.20 (ladder step 1)
   and then peaks at 80.6 GB (limit 76 GB); the HF-generation reference and SFT at micro-batch 16 run out of memory.
   With vLLM on a second GPU the trainer alone allocated 66.3 GB. **Recommendation: two GPUs.**
2. **The fp16 recipe:** SmolLM2-360M overflows fp16 (fp32 hidden states up to 78,800 > 65,504; loss NaN, every GRPO
   update skipped); 1.7B fits with 1.4× headroom (46,700). bf16 autocast matches fp32 at both sizes (diagnostic).
   **A bf16 recipe is needed for 360M and advisable for 1.7B — your call (a recipe change, A37).**
3. vLLM `sync_err` is 0.0022–0.0028 at both sizes (R12 limit 0.002).
4. R10 curvature at 1.7B needs micro-batch 1 (84.5 s per HVP; 4 × 92 HVPs ≈ 8.6 A100-h).

## Needs human decision

1. **Part 3 runs without a step-300 optimizer state (PREREG P3.0).** No X1 run and no D run at RL LR 3e-5 has its
   step-300 `trainer_state.pt` on the Hub (Phase 1 pruned it; the W6 D copies did not include it), so they cannot
   "resume" with the same optimizer state. Default (pre-registered, Phase 1.5's A1/A4 precedent): re-run each from
   step 0 with the same config to 1,500 (X1 9 runs ≈ 100 T4-h ≈ $17; D 6 runs ≈ 40 T4-h ≈ $7). Option: resume the
   step-300 weights with a fresh AdamW state (≈ 20 % cheaper; a different procedure, labelled). These runs are last in
   the Part 3 queue, so nothing waits on the answer yet.
2. **More lanes (answered 15:55: read-only SAS approved; A36).** *(was:)* Azure ML's low-priority T4 cluster (6 nodes, separate quota) writes to blob storage, not
   the Hub; it can take Part 3 runs only with a blob → Hub copy (a short-lived read-only SAS, as in Phase 1.5 W8). Colab
   (your account and Abhinav's) can push finals only if an `HF_TOKEN` is put in Colab's Secrets panel. Kaggle: one
   account (`first`), weekly quota back on 2027-01-02 05:30 IST.

3. **(answered 23:2x: Azure ML; A39.)** *(was:)* **P3.2 X1 is stalled on Colab (22:50).** All six Colab lanes stopped after one 300-step segment each (logs end
   with the step-300 push ≈ 18:25 IST; every tab shows "Reconnect"): 4 runs are at step 300 on the Hub, 5 at step 0.
   At one segment per account per session, 1,500 steps take about five sessions per run. Options: (a) keep X1 on
   Colab — you reconnect the six lanes whenever they get a GPU (each resumes from the Hub); (b) move X1 to the Azure
   T4s once P1.2's k = 16 runs end — the pre-registered estimate was ≈ 100 T4-h ≈ $17 for all 9 runs, which with the
   ≤ $37.42 spent so far would go past the $60 cap, so it needs your OK; (c) a mix (Colab for the 4 runs at 300,
   Azure for the rest).

## Part 1 estimate (R9, before its first GPU step; cap $60 Azure)

P1.0 43 SFT runs ≈ 2 A100-h; P1.1 58 models ≈ 6 A100-h + c(u) ≈ 1 A100-h; P1.2 18 T4 runs ≈ 45 T4-h + ≈ 1 A100-h of
measurements; P1.3–P1.5 ≈ 4 A100-h → **≈ 14 A100-h ($13.6) + 45 T4-h ($7.9) ≈ $21.5** (plus ≤ $7 if R11 adds k = 16).
Phase 1.6 spent before Part 1: $0.

## Running (2027-01-01 01:02 IST)

- **Part 1:** all done except P1.2's k = 16 (6 runs): four on the T4s (two evicted 00:09 and resumed), two paused at
  step 94 on the A100 (A40), resuming after Part 2's last A100 jobs. Then their measurements, c(u) of P1.2, P1.6.
- **Part 2 (A100, one job at a time):** 1.7B GSM8K smoke running (clean GPU); then 1.7B curvature at micro-batch 1,
  lm-eval for both sizes, then the cost sheet (P2.3) and the human decisions (bf16; second GPU).
- **Part 3:** P3.1 ✅ (6 seeds), P3.3 ✅ (6 D runs, copied to the Hub with the read-only SAS, which was deleted
  after the copy); P3.2 X1 on all six Azure ML nodes (s1 B, s2 A, s2 B, s2 C resumed from their Colab step-300
  checkpoints; s0 A, s0 B from step 0); s0 C, s1 A, s1 C go to the first free T4 or, after Parts 1–2, the A100 (A40).
  **The Colab lanes must stay disconnected.**
- **Events since 22:00:** A100 evicted 21:39 → back 22:29, evicted ≈ 00:37 → back 00:45; T4-03 and T4-04 evicted 00:09
  → back 00:10; every job resumed. Fixed: the Part 2 job's own process held ≈ 15 GB after an in-process re-conversion
  (now a subprocess); lm-eval lacked protobuf; a retried smoke reused finished run folders; a queue state entry I wrote
  crashed the queue for 6 min.

---

# Phase 1.5 status

Updated: 2026-12-30 18:44 IST (times from the clock). Prompt: `claude-code-prompt-phase15.md` (edited by the human
2026-12-29: all waves on Azure Spot; Kaggle/Colab one account each, small jobs only). Pre-registration:
`configs/phase15/PREREG.md` (R1–R9, gates verbatim, wave designs, amendments A1–A4). Decision log:
`results/phase15/decisions.jsonl`. Queue: `tools/p15_dispatch.py` (jobs in `configs/phase15/jobs/`).

## Needs your decision (made provisionally overnight; reversible)

1. **W7 task set (A20).** R4's harder Track S set failed its B_S pass@1 ≤ 0.70 check on every R4 choice, so per the X1
   precedent it was stopped; W7 runs on the **main Track S config**. RL seeds 1–2: **restored by your answer (A24)**.
   Still open: the main-config choice itself (the alternative is no W7 RL, "not run (R4)", as W4).
2. **Checkpoints not on the Hub (W8): DONE (you said yes, 16:10, to a short-lived read-only SAS).** The RL runs that
   ran on Azure ML lanes had their checkpoints only in the workspace blob store. A container SAS (read only, HTTPS only,
   expires 22:10 IST) was written straight into a file on crl-t4-01 (same region; never printed or committed) and
   `tools/p15_blob_to_hub_vm.py` copied each run to `runs/<run>/checkpoints/` on the Hub (sizes checked, one commit per
   run) from the manifest of `tools/p15_blob_manifest.py` (without `trainer_state.pt`). First pass 16:13–16:23: 33 runs,
   116 folders, 48.3 GB, 0 failures; a rebuilt manifest then found 0 folders missing. Second pass (A33.1's six lanes)
   18:00–18:02: 6 runs, 12 folders, 3.9 GB, 0 failures. **The SAS file was deleted on the VM at 18:02.** `HUB.md`
   (rebuilt 18:41) lists no run whose checkpoints are only in the blob store; the runs not on the Hub are the ones
   whose checkpoints were never kept (Kaggle `drop_checkpoints`, Colab, 9 Azure ML SFT lanes).

## Where the conclusion stands (18:44 IST, A32 and A33 complete) — read this first

- **Verdict: NO-GO** by the pre-registered Decision (G3 failed at 08:47 on 2026-12-29). Unchanged.
- **But its stated reason is not supported.** A methods review (a second model, 04:20) showed G3's matched-accuracy read
  favours the cooled-down model by construction. Pre-registered before the new data (A28–A31), on **6 pretraining
  seeds**: at **matched update norm** the cooled-down model B forgets more than the constant-LR model C under SFT at
  every LR — 3e-5 +0.0011 ± 0.0005 (6/6 seeds), Holm p 0.002; 1e-4 +0.0054 ± 0.0007 (6/6), Holm p < 0.001;
  2e-4 +0.0091 ± 0.0026 (6/6; A32.3, outside the Holm family); 3e-4 +0.0176 ± 0.0050 (6/6), Holm p < 0.001 nats.
  Every seed × LR pair is positive (24/24, sign test). A28's matched-steps reading holds at 1e-4 and 3e-4 (not at
  G3's 3e-5), so A28's fixed text applies.
- **RL** (W1's measurement, 6 seeds): B − C at matched RL LR 3e-5 +0.0022 ± 0.0010 (6/6); at matched update norm
  (interpolated) +0.0029 ± 0.0007 (6/6); **at a directly matched move (A32.2, C at 2.6e-5, norms B 3.68–4.04 /
  C 3.79–4.10) +0.0030 ± 0.0005 (6/6, p < 0.001)**.
  - **Small move (A33.1):** at matched RL LR 1e-5 there is no difference (+0.0001 ± 0.0004, p 0.201), but there C
    moves more than B (‖Δθ‖ C 1.98–2.10 vs B 1.53–1.64). With C at 7e-6, so the moves match (B 1.53–1.64 / C 1.56–1.68), **B − C
    = +0.0005 ± 0.0003 (6/6, one-sided p 0.002, 2-sd rule met)**; C read at B's norm gives the same +0.0005 (6/6,
    p 0.002; extrapolated slightly on 5 seeds).
  - **Large move (A33.2, now 6 seeds):** matched RL LR 1e-4 +0.0099 ± 0.0111 (5/6, p 0.040, 2-sd rule not met);
    C at B's norm (between its 3e-5 and 1e-4 finals) **+0.0123 ± 0.0113 (5/6, p 0.023)**; without seed 1, where C
    gained no RL accuracy (A18's clause), +0.0158 ± 0.0084 (5/5, p 0.007). Noisy, same direction.
  - So at every RL move size tried (‖Δθ‖ ≈ 1.6, 4, 11) B forgets more than C once the move is matched, as under SFT.
- **Second model family (A32.1, Track S = SmolLM2-135M, one pretraining seed, 3 SFT seeds):** B_S − C_S at matched
  norm: 1e-5 −0.0000 ± 0.0001 (no difference); 3e-5 +0.0004 ± 0.0000 (3/3, Holm p 0.005: B_S forgets more);
  1e-4 +0.0004 ± 0.0003 (3/3, Holm p 0.132: no difference shown; val_mix +0.0013, p 0.008). Same direction,
  about a tenth of Track N's size, and within one pretraining seed only.
- **Noise checks (A32.5, engineering):** changing only the SFT data order moves Track N's matched-norm B − C by 0.0008
  on average (0.0002–0.0018), about the pretraining-seed sd at 1e-4 (0.0007); every value stays positive. One Track S
  run done on both an A100 and a T4 gives identical numbers to 5 decimals (`results/phase15_gpu_check/`).
- **Probe (A30, now 6 seeds):** mixed by A30's rule. R at t = 1: 1.28, 1.19, 1.93, 2.14, 1.61, 2.80 (all > 1; seeds 0–1
  below the 1.5 cut); the random-direction control is noisy (1.03, 0.73, −3.72, 0.71, 1.18, 2.60), so the probe is
  weak evidence either way.
- **W5 at matched RL LR (A31):** the thesis' prediction does not hold at matched LR.
- **Size:** small next to B's lower val_fwe (B stays below C after every SFT run; ROBUST.md per-seed table).
- **Dose mediation on 36 points per LR (A27):** within a seed, dose predicts final pass@1 (ρ +0.72 at 3e-5, +0.96 at
  1e-5); given pre-RL pass@1 it is +0.05 (perm p 0.78) at 3e-5 and +0.38 (perm p 0.036) at 1e-5.
- **W7 (Track S RL) with all RL-seed replicates:** `analysis/phase15/W7.md` (A_S − B_S same sign as Track N; C_S − B_S
  and D_S − B_S within Track S's RL-seed noise; R1 not saturated at the 1,500 cap).
- Everything: `docs/PHASE15.md` (generated), `analysis/phase15/ROBUST.md`, `PROBE.md`, `MEDIATION.md`; for a reviewer:
  `docs/phase15/FOR_REVIEWERS.md`.

## Finished (18:41 IST) — A33 (your "use all available gpus"): does the RL result hold at other move sizes?

Pre-registered 15:41, before any of its runs; exploratory, no gate. A33.1 (C at RL LR 7e-6, seeds 0–5, with W1's
measurement) ran on six Azure ML nodes (the quota's 24 cores); all six lanes were Completed by 17:50. A33.2 (B and C at RL LR 1e-4,
seeds 3–5) ran on crl-t4-01 … -04, and their six measurements ran on the T4s as each final reached the Hub; the last two
finished at 18:33. `runs/watch/finish_a33.py` rebuilt every table and doc, logged the A32/A33 entry (18:41), committed
(`826223d`), stopped the queue and deallocated all five VMs (18:42; checked: all "VM deallocated").
Kaggle (weekly 30 GPU-h used) and Colab (both accounts at their usage limits at 15:45) had no GPU to give.
Events today: the A100's disk filled (five A32.1 runs failed 3 times; moved to the T4s, PREREG note 14:36); the laptop
rebooted at 15:33 (watchers restarted; the VMs kept running); the A100 regained Spot capacity by itself ≈ 17:26 with
nothing queued for it and was deallocated by hand at 17:50.

**Spend:** `analysis/phase15/SPEND.md` (18:36): ≈ **$81.29** of attributed GPU time for all of Phase 1.5 (36.4 A100-h,
135.8 T4 VM-h, 179.6 T4 Azure ML-h). Job time only: idle VM time, disks and storage are not in it.

## Deliverables (prompt §6)

- [x] `configs/phase15/PREREG.md`: R1–R9, G2–G6, wave designs, dated before any GPU step; amendments A1–A33 dated (A33 at 15:41, before its runs).
- [x] W0: tests (191; the 2 errors of a stale stub in `tests/test_post_stage.py` fixed 2026-12-30); GPU smoke = Phase 1's first rows (A3.18).
- [x] `results/phase15/decisions.jsonl` (36 entries: rule applications and exploratory logs, with inputs and outcomes).
- [x] W1 tables + figures; **G2 FAIL**.
- [x] W2 SFT (36 + R8 extras), SFT-vs-RL figure; **G3 FAIL** → NO-GO.
- [x] W3a (R3), W3b + **G6 PASS**, W3c curves + saturation table, **G4 PASS**.
- [x] W4: R4 froze no OOD config (all five kinds discarded, A17), so W4 RL "not run"; SFT OOD done; four-way table; **G5 not evaluable**.
- [x] W5 (k = 4, A9.5): prediction does not hold.
- [x] W6: six-seed table, **R5 TOST (both equivalent)**, **mediation on 36 points** (A27; raw and seed-stratified, logged).
- [x] W7: table at SmolLM2's batch with C_S, D_S and RL seeds 1–2 for A_S, B_S (logged; harder set failed R4's check, A20 → main config); measurements finished 12:04; A32.1 adds Track S SFT B_S vs C_S on 3 SFT seeds.
- [x] `docs/PHASE15.md` ✓ (reasons reworded after the review, A29.5; robustness section), dossier ✓ (§ 13–14), `docs/PHASE2_DESIGN.md` ✓, verdict with reasons ✓, reviewer guide ✓, Notion ✓ (A33 entry 18:44).
- [x] **Review pack** (19:35): `docs/phase15/review/` (19 pages: every table, 24 graphs, PREREG + amendments verbatim, decision log, code, all 299 runs, threats and open checks), also in Notion as the sub-page "Phase 1.5 review pack".
- [x] Spend ledger ✓ (`analysis/phase15/SPEND.md`, ≈ $81.29); all VMs deallocated ✓ (18:42); Hub has every kept checkpoint ✓ (`analysis/phase15/HUB.md`; the Azure ML ones copied with the SAS, item 2 above).

## Done

W0, W2 (36 + 3), W3a (edge checks), W3b (replicates), **W3c Set 1** (9 runs to 1,500), W4 calibration + W4 SFT (9),
w2x probe (6), **W5** (seeds 0–2 × A/B at k = 4: A 0.807/0.823/0.749, B 0.857/0.868/0.856 at 300), **W6 seed 3**
(pretraining, export, pre-RL measurements, RL: B 0.894 and C 0.920 at 1,500, D at 300), W6 seed 4 pretraining +
export, W7 pretraining (s15-stable, B, C, D), calibration, **W7 SFT** (B_S sweep: 1e-5 0.976, 3e-5 0.977, 1e-4 0.969 →
R8 pick 3e-5; A_S at 3e-5: 0.067 → 0.875, val_mix +0.005 nats vs B_S's +0.001).

## Decisions so far (results/phase15/decisions.jsonl)

- **G4 PASS (12:21):** W3c Set 1 saturates at the 1,500 cap (R1); residuals within 1.5 seed sd for A, B, C (fit slope ≈ 0.05: the arms converge to 0.90–0.92); B − A +0.017, C − A +0.023, B − C −0.006. R2: no collapse.
- **A18 probe (exploratory):** B, C at 3e-4: B − C forgetting +0.020 ± 0.015 (< 2 sd); positive on every seed at 1e-4 and 3e-4 → "not reproduced at 81M up to the largest ‖Δθ‖". W4 OOD SFT: B − C forgetting ≈ 0.
- **G3 FAIL (08:47; A18):** at matched in-distribution accuracy B's forgetting is not above C's (−0.0009 nats, sd
  0.00015; at matched steps +0.00003 ± 0.00035); B − C gain −0.35. **NO-GO for scaling the original question** per the
  Decision. Reading: no excess forgetting (not "cooldown protects"). SFT's KL ≈ RL's at the picks, so SFT is not a
  larger move here; exploratory probe at 3e-4 queued (reading fixed in A18).
- **R8 (final, 10:05):** A 1e-4 (3e-4 tried: 0.681 < 0.802), B, C, D 3e-5; all interior. Table: `analysis/phase15/W2.md`.
- **G6 PASS (R7):** hardware +0.001 / −0.003; RL-seed sd 0.0032 (A), 0.0028 (B).
- **R3 (all formal):** A, C, D keep 3e-5 (1e-4 means 0.686 / 0.632 / 0.763 vs 0.776 / 0.821 / 0.842).
- **R4 / W4 (A17):** all five OOD kinds discarded; W4 RL not run; **G5 not evaluable at 81M**; W4 SFT on gcd 2 + base 4.
- **R1 (W3c set 1):** "continue" at 300, 600, 900, 1,200 (at 1,200 A +0.025, B +0.013, C +0.025 per 200 steps; gaps B−A +0.020, B−C −0.003, C−A +0.023): Set 1 runs to the 1,500 cap, so W6's B and C RL run 1,500 steps.
- **A100 scheduling (A16)**; queue race fixed (a job is re-checked for DONE/holds right before it starts).

## W0 (code, tests, pre-registration)

| Item | State |
| --- | --- |
| 1 PREREG.md | done (`6be855f`), amendments A1–A4 + time correction (`d4182f8`) |
| 2 extension test | done (3 → 6 equals one run; `keep_every` boundaries kept with optimizer state; never-pruned W3c jobs) |
| 3 RL-seed knob | done (`RLSeedKnobTest`) |
| 4 updates_per_batch k = 2/4 | Phase 1 test covers k = 2; k = 4 + reference PPO-clip test **to do** |
| 5 forgetting measure | done (`--measures loss`, `val_fwe`; val_fwe shard fetched, sha256 = manifest) |
| 6 pass@k after RL | done (`rl/passk_after.py`, `rl/klmeasure.py` exact KL) |
| 7 SFT script | done (`sft/sft.py`, 4 tests incl. lr 0 byte-identical) |
| 8 OOD kinds + leak scan | kinds done (stream byte-identical to Phase 1, tested); scan running |
| 9 decide.py | done (R1, R2, R3, R5, R7 + tests) |
| 10 dispatcher | done (Phase 1.5 queue, cmd jobs, atomic slot script); W2/W4/W6/W7 job templates to do |
| 11 GPU smoke | W1 smoke running; RL/SFT smoke to do |

Tests: `tests/test_phase15.py` 21/21, Phase 1 suites of touched modules 49/49 (local CPU, tiny models).

## Decisions taken (human, 2026-12-29 ≈ 00:49) — PREREG A4

- W3c runs straight to 1,500 steps (R1 applied at each boundary to the logged curves).
- Checkpoint repo `vivek008g/cooldown-rl-phase1-ckpts` made **public** (it was full); the VMs uploaded every Phase 1
  RL final they held (all 5 done 01:08).
- Fleet: 1 Spot A100 80 GB + 4 Spot T4s, no quota request.
- Added: C, D at RL LR 1e-4 (edge check); E05–E50 for seeds 3–5 in W6; a G6 fail = pooled CIs, not NO-GO.

## Facts found (2026-12-29)

- **No Phase 1 RL run kept its step-300 optimizer state** (`prune_finished` deletes `trainer_state.pt`), so W3c
  re-runs its 21 runs from step 0 (PREREG A1/A4).
- **3 RL finals are lost** (Colab: F s0 3e-5, F s1 1e-5, F s1 3e-5; weights never left Colab). W1 measures the
  other 86 (`configs/phase15/w1_plan.json`).
- A Spot A100 allocation failed at 00:30 (`OverconstrainedZonalAllocationRequest`) and succeeded on a retry at 00:38.

## Spend (Azure Spot; retail prices 2026-12-29: T4 $0.164–0.179/h, A100 80 GB $0.970/h)

Phase 1.5 so far: 4 T4s + A100 up since ≈ 00:31 → ≈ 0.65 h × $1.66/h ≈ **$1.1** (plus disks, cents).

| Wave | Estimate (measured rates: T4 11.8 s/step, A100 slot 12–22 s/step) |
| --- | --- |
| W3a + W3b + C/D edge (13 T4 runs, 2 A100 runs, 300 steps) | ≈ $2.4 T4 + ≈ $1.9 A100 |
| W1 (86 finals: losses + pass@64 + KL; trace for 14) | ≈ 3–4 A100-h ≈ $3.5 |
| W3c (21 runs × 1,500 steps on T4) | ≈ 117 T4-h ≈ $20 |
| W2 (36 SFT runs) | ≈ 3 A100-h ≈ $3 |
| W4 (calibration + 9 RL to 1,500 + 9 SFT) | ≈ $10 |
| W5 (18 runs, k = 2/4/8) | ≈ 48 T4-h ≈ $8 |
| W6 (pretraining seeds 3–5 incl. E arms ≈ 6B tokens; RL A/B/C/D to the saturation step + E arms) | ≈ $20 |
| W7 (Track S at SmolLM2's batch, harder set, RL + SFT) | ≈ $15 |
| **Total projected** | **≈ $100–110** with A6 (W4 on 6 seeds, W7 RL to 1,500); no cap (A6) |

## Needs human decision

Nothing open. No money cap (A6). **Scope cut to the gates (01:46, PREREG A9; human: "4 days is too much"):**
W3c = A, B, C on the main tasks only (no X1, no D); R1 stops a set at its saturation step; W6 = seeds 3–5 with
B, C (+ D merge), RL for B, C to the saturation step and D to step 300; W4 on 3 seeds; W5 = k = 4 only; W7 RL at one
LR per arm + RL seeds. Side runs (C/D 1e-4 edge, 3 RL-seed replicates) on one Kaggle account (A7).
RunPod: every 4090 out of capacity and $4.45 left, so nothing was started (A8 not carried out).

**Timeline (measured rates, worst case at the 1,500 cap; R1 stops cut the long runs):** T4 ≈ 160 T4-h (W3c 52, W4 52,
W6 RL 39, W5 17) ≈ 40 h on 4 T4s, ≈ 25–30 h if sets saturate by 900–1,200 steps; A100 ≈ 30–40 h (W1, W2, W4 calibration
+ SFT, W6 pretraining ≈ 5 h, W7 pretraining + RL). ⇒ **≈ 1.2–1.7 days**. G2 (W1) and G3 (W2) by ≈ 09:00 today;
G6 (W3b) by ≈ 05:00; G4 (W3c) ≈ 12–17 h; G5 (W4) and R5 (W6) last.

---

# Phase 1 status (archived; last updated 2026-12-28 16:30)

Updated: 2026-12-28 16:30 (Asia/Kolkata). Target (human, 01:45): Track S and all RL done by 11:00 IST.
Round 2 (prompt `claude-code-prompt-stage4-round2.md`): decisions D1–D4 and Q1–Q3 applied below; $10 added (balance $13.08).

## Running right now (03:35 IST)

| Job | Where | What | Progress | ETA (estimate) |
| --- | --- | --- | --- | --- |
| RL-LR sweep (wave 1) | both Kaggle accounts | 18 runs | **done**: 18/18 counted; pre-registered picks **A 3e-5, B 1e-5** (`analysis/STAGE4.md`) | done |
| X1 cell check | Colab (Abhinav) | seed-0 A, B on mul 5 + sort 10 | **done**: B pass@1 0.255 / 0.573 (≤ 0.70: X1 proceeds); A 0.015 / 0.057. Kaggle copies still queued (duplicates; cross-check if they run) | done |
| **All remaining RL: Azure** | 10 Spot T4s until ≈ 02:45, then **4 T4s (southcentralus, centralindia) + 1 Spot A100 80 GB** (southeastasia: its 24 vCPUs hold either 6 T4s or the A100) | 63 Track N jobs: **10 done at 02:05** (7 Azure + 3 Colab); the rest run from one queue (`tools/azure_dispatch.py`): each job goes to the first free GPU slot (T4, or one of the A100's GRPO slots; fp16 both, amendment in `configs/stage4/RL_LR_PREREG.md`); X1 first (longest), then wave 2, then KL; a failed job is re-run (≤ 3 attempts), an evicted VM restarted | southeastasia T4s and crl-t4-01/02 drain at their next run boundary (≈ 02:20–02:45; no run cut), then join the queue | target ≤ 11:00 |
| RL wave 2, Colab | Abhinav's account | seed-1 F 1e-5 | **done** 01:15 (pass@1 0.755 → 0.859, collected); a second Colab lane was refused at 02:00: *Cannot connect to GPU backend (usage limits)* | done |
| RL wave 2 done so far | Colab nsut + Abhinav | seed-0 F 3e-5, seed-1 F 3e-5 | **done** (300 steps, 0 skipped); pass@1 0.656 → 0.837, 0.755 → 0.848 (`results/stage4/colab/`) | done |
| Kaggle | — | nothing left queued: the 11 kernels moved to Azure (kl, x1, wave2-c, -d, -e, -p1..p6) were all deleted while QUEUED with no outputs (≈23:58, ≈00:16, 00:35) | — | — |
| Safety on Azure | `tools/azure_watchdog.py` every 10 min; `tools/pull_azure.py` every 15 min | restarts an evicted Spot VM and resumes its lane (finished runs skipped, unfinished resume from their checkpoint); deallocates a VM once all its runs are finished and on the Hub; copies finished runs to `results/stage4/azure/` | running | — |
| Kaggle q-lanes (human: "if azure is busy … run on colab and kaggle accounts, on all the accounts") | 12 kernels, 2 per account on all 6 accounts (`configs/stage4/kaggle_q_plan.json`), 2 jobs each = the queue's last 24 | held from the dispatcher; `tools/kaggle_q.py` deletes any still QUEUED at 02:50 (no outputs) and releases its jobs, collects finished ones | all 12 **QUEUED** at 02:07 (Kaggle's T4 queue has been backed up since 21:30) | — |
| Colab | all accounts | — | **no GPU anywhere today**: Abhinav, nsut and memcode refused at 02:00–02:10 (*usage limits*); accounts 0 and 1 were out earlier | — |
| **Track S C_S re-run** (human: "Re-run C_S once on azure using best machine") | Spot A100 80 GB `crl-a100-01`, created by `a100_launch.sh` when southeastasia's quota frees (≈ 02:45); pod S's software (torch 2.8.0+cu129) | `--plan tracks_c2`: s-C's exact job as **s-C-r2** (stability-watched) → **s-D-r2** → measure A_S, B_S, C_S-r2, D_S-r2 → calibrate C, D (pre-registered `configs/stage3/TRACK_S_C_RERUN.md`, 01:52) | waiting for the quota | ≈ 05:00 (estimate) |
| Track S RL (A_S, B_S, C_S, D_S × the two Track N picks = 8) | the A100's GRPO slots only (one GPU type for all of Track S) | frozen task config `configs/stage4/task_config_track_s.json` (add 3, sub 2, sort 7; `Final answer:`) | A_S, B_S start when the A100 is up; C_S, D_S after the re-run | ≈ 08:00–10:00 (estimate) |
| **Spot evictions** | crl-t4-03, -04 (centralindia) evicted ≈ 01:46 | the watchdog restarted them, but the resume crashed on a log line the kill had cut (`json.JSONDecodeError`): rl-n-s0-E05-lr3e-5 and rl-n-s1-E05-lr1e-5 lost their progress past their last checkpoint (≈ step 125) | **fixed** (`rl/grpo.py` `read_log_rows`, test `EvictionResumeTest`); both resume from their checkpoints on their own VMs via the dispatcher | — |
| Pod M (measurements) | Runpod `cz2iqhl9mshw3k` | | **done** 21:45: 49/49 steps, self-terminated (console checked) | done |
| Track S data rebuild | Kaggle CPU `gvivek008/cooldown-phase1-s1-data-s-final` | `data.build --track S` with `Final answer:` (D4) | **done** 17:10: rc 0, leak check 0, 10/12 shards byte-identical, marker scan clean (`analysis/STAGE1.md`) | done |
| Pod S (Track S), attempt 2 | Runpod RTX 4090 `p6s4r6cbbkibu6`, 19:52 → 00:06 IST, self-terminated (console: no pods, spend $0.000/h, balance $4.50) | re-warm → s-B, s-C → s-D → export → measure → calibrate (`134fe18`) | **ended, partly failed** (`results/stage3/track-s/`): re-warm ✓ (0 non-finite); **B_S ✓** (2,108 steps, 0 non-finite, full val_mix 2.315); **C_S DIVERGED**: loss NaN from step 1,109 (≈ 291M tokens, constant 3e-3; grad-norm 1.13 at step 1,107, 0.55 at 1,108), NaN for the remaining 1,000 steps (the early-stop watch covers stable runs only, so it ran to the end); **D_S = NaN** (merge includes NaN snapshots; snapshots up to 277M tokens are finite); measure **failed: CUDA OOM** on A_S (another process held 5 GB); calibration A_S, B_S done, C_S cut by the time cap | cost ≈ 4.23 h × $0.89 ≈ $3.77 (estimate from the rate; matches the balance drop) |
| Pre-RL pass@k | Colab | 30 models | **done** 21:10 (`results/stage3/passk-colab/`) | done |

## Done since last update

- **Azure GPU path found** (`analysis/AZURE_OPTIONS.md`): spot quota raised by auto-approved support requests (8 vCPU in scus/cin, 24 in sea). Spot **T4** scus 27,620 tok/s nano (Track N ≈ $13.7) and spot **A100 80 GB** sea 194,988 tok/s nano / 83,632 smollm2 (Track N ≈ $10.5, Track S ≈ $3.2) benchmarked and deleted; probe spend ≈ $0.35. H100/A10 are NotAvailableForSubscription; no 4090 on Azure. Results `results/stage0/azure-bench-*.json`.
- **Every Track N arm is trained on all three seeds** (A, B, B′, F, C, D, E05, E10, E25, E50 × seeds 0-2; every run
  0 non-finite steps). Means of full val_mix: A 3.268, B 3.083, B′ 3.079, F 3.089, C 3.238, D 3.103.
- **G1 PASSED** on three seeds (`analysis/STAGE3.md`, `analysis/fig/stage3_g1.png`): C − B = 0.1538 / 0.1557 / 0.1541
  nats, std of C over seeds 0.0037 (rule: ≥ 3× std, i.e. 0.011); B < A on every seed. RL may start.
- **Dose-response on three seeds** (`analysis/fig/stage3_dose.png`): share of B's gain over C reached by decaying over
  5 / 10 / 25 / 50% of the branch = 42-43 / 57-58 / 76 / 89%, the same on every seed to within one point.
- **Pre-RL sharpness, three seeds:** B's Hessian trace is 33-35% above A on every seed (1356 / 1345 / 1300 vs
  1018 / 997 / 980), λ_max 12-32% above; C is as flat as A (seeds 0, 2). B's task-token entropy is 3.3-4.5× lower.
- **Calibration (seed 0) froze the Stage 4 task config**: 3-digit multiplication + 8-item sorting,
  `configs/stage4/task_config_track_n.json`. Pre-RL pass@1: A 0.23 / 0.26, B 0.60 / 0.78, C 0.35 / 0.43.
- **Marker scan (20,000 Hub docs per source):** `####` starts a line in 0 FineWeb-Edu documents (Track N unaffected)
  and in 16% of FineMath-4+ documents (Track S affected). `results/stage1/marker_scan_hub20k.json`, `analysis/STAGE1.md`.
- **Stage 4 pilot passed** (`results/stage4/pilot-n-s0/`): GRPO with vLLM on 2 × T4, seed-0 A and B at RL LR 1e-5 for
  15 min (49 / 48 steps, 0 skipped). **14.8 s per step** (8.0 s generation, 6.8 s training), so a 300-step run with
  13 evals takes ≈ 85 min. Eval pass@1 (T = 1.0, 512 problems), step 0 → 25: A 0.229 → 0.520, B 0.712 → 0.788.
  Exploratory only: one LR, 25 steps.
- **All four pods finished and are gone**: `seed0-a` (01:09 UTC), `seed0-b` (04:15), `seed2` (06:07), `seed1` (06:12),
  each status ok and self-terminated; the Runpod console lists no pods (checked 06:36 UTC).
- **Weights of all 10 arms × 3 seeds are public on Kaggle**: `vivekgupta008/cooldown-phase1-n-s{0,1,2}-weights`
  (checked from the second account). Every finished project kernel on both accounts is public; new kernels and
  datasets are public by default (`3c94d9f`).


## Decisions applied (human, 2026-12-27 round 2)

| Item | Decision | Done |
| --- | --- | --- |
| D1 density saturated | (a) wider σ {0.03, 0.1, 0.3} + the task condition | `configs/stage3/MEASURE_AMENDMENTS.md` (amendment 1); `analysis/measure/taskacc.py`, `density_both`; runs on pod M |
| D2 money | $10 added, balance $13.08 | plan below |
| D3 off-the-shelf SmolLM2 RL | dropped | recorded in UPDATES; nothing deleted |
| D4 Track S marker | `Final answer:` (Track N keeps `####`) | `tasks/gen.py` MARKERS, verifier reads the config's marker, test that Track N stays `####`; rebuild kernel pushed |
| Q1 B near the ceiling | (a) + (b) + extension X1 | `configs/stage4/EXTENSIONS_PREREG.md` (`996dd8a`, before any step-300 eval): X1 = mul 5 + sort 10, closest cells (no cell met both constraints) |
| Q2 repetition saturated | report as pre-registered + after the marker | `rl/metrics.py` repetition_after_marker (logged per step in new runs) |
| Q3 interpolation | run on pod M | 3 × (A→B, C→B), 11 points |

## Needs human decision

- **16:30 — EVERYTHING HAS RUN. Nothing is running; every Azure VM is deallocated (not deleted).**
  - **Track S measurements done (16:15):** trace A_S 1,006, B_S 1,071 (+6%), Cx 933, Dx 801; λ_max 118.6 / 116.2 / 131.7 / 119.4; entropy 0.046 / 0.003 / 0.007 / 0.005; density 1.0 everywhere; no loss barrier (`analysis/STAGE3_S.md`, commit `79a7419`).
  - **Incidents:** a fifth A100 Spot eviction at 14:41 (5 min after B_S finished) and a laptop reboot at ≈ 14:54 that killed the watchers and wiped the scratchpad. The A100 was restarted by hand at 14:57; the watchers now live in the git-ignored `runs/watch/`. Cost ≈ 20 min.
  - **Review dossier:** `docs/REVIEW.md` (generated by `tools/build_review.py`), also a sub-page at the top of the Notion page. It holds every number, figure and run, the coverage against the spec, the incidents, the caveats and the open decisions.
  - **Needs your decision:** (1) GO/NO-GO; (2) Cx/Dx for Track S; (3) the full HF Hub; (4) keep or delete the deallocated VMs (4 T4s + the A100).
- **13:30 — the Track S measurement is still running (ETA ≈ 16:00, estimate).**
  - A fourth A100 Spot eviction (≈ 12:36) cut attempt 1 after A_S and B_S were fully measured and Cx's trace was done. Its log is kept.
  - **My error:** its script had a 2-hour `timeout`; one model takes ≈ 38 min, so it would have been cut before Dx anyway.
  - Re-run: one process per model, no time cap, each finished model kept across evictions (`a100_measure3.sh`). The 4 models first ran in parallel (12:55), but the GPU time-slices them, so this gained nothing and banked nothing until the end. Since 13:28 they run one at a time.
  - Done in the re-run: the interpolation (A_S→B_S and Cx→B_S: no loss barrier). Running: A_S, then B_S, Cx, Dx.
  - `finisher3.sh` commits it to `results/stage3/track-s/measure-s-r2/` and deallocates (does not delete) the A100; `a100_keepalive.sh` restarts the A100 after an eviction.
  - Preliminary (attempt 1): trace A_S 1,006 ± 18, B_S 1,071 ± 19 (+6%; Track N +33%); λ_max 118.6 vs 116.2; entropy 0.046 vs 0.003.
  - **Fixed:** commit `4bd3190` (10:46) deleted the C_S verdict, the Track S RL table and the Cx/Dx calibration from `analysis/STAGE3_S.md` by mistake; restored in `e19356a`.
- **10:50 — STATUS AT THE 11:00 TARGET.**
  - **Done:**
    - All Track N RL: 81 runs (07:45).
    - The C_S re-run: unstable 2 of 2.
    - **All Track S RL**: 8 runs on the A100 (10:44). A_S 0.209 → 0.899 / 0.873; B_S 0.948 → 0.982 / 0.973; exploratory Cx and Dx end at 0.974–0.981.
    - The Cx/Dx calibration.
    - Write-ups: `analysis/STAGE4.md` § Wave 2, `analysis/STAGE3_S.md`.
  - **Still running: the Track S measurement** (A_S, B_S + exploratory Cx, Dx).
    - It is alone on the A100 since 10:44, ETA ≈ 12:00–12:45.
    - `finisher.sh` commits it, then deallocates the A100 (does not delete it).
    - Why it is late: contention with 4 GRPO slots (A_S's Hessian trace alone took 54 min), and an eviction at 10:17 that restarted it.
  - **Needs your decision:**
    1. The Phase 1 GO/NO-GO (`STAGE4.md`: the GO conditions are met by A–B only, with 3 caveats).
    2. Adopt the exploratory Cx/Dx for Track S, or not.
    3. The HF Hub is full: free space, make the repo public, or upgrade.
    4. Delete or keep the 4 deallocated T4s and the A100 after the measurement. All are kept until you say.
- **07:55 — TRACK N RL IS COMPLETE** (all 63 jobs + wave 1 counted; 0 failed the counting rule; every run on a T4). The write-up is in `analysis/STAGE4.md` § Wave 2, with 3 new figures.
  - **H2 (pre-registered): no.** After RL, B is not below A, C or D.
    - **A − B = −0.067** (95% CI [−0.107, −0.028]; all 3 seeds negative; 2.8 pooled seed sd). B ends *higher*.
    - **C − B = −0.023** (CI includes 0).
    - **D − B = −0.002**.
  - **H6:** final pass@1 *rises* with cooldown length (1e-5: monotone, ρ = +1.00, C 0.779 → B 0.843; 3e-5: ρ = +0.77).
  - **H3:** Δ tracks flatness (ρ trace −0.75, entropy +0.87), but headroom explains it better (ρ(Δ, pre-RL pass@1) = −0.98).
  - **KL = 1e-3** changes nothing (each arm moves by less than 0.005).
  - **X1: "persists"** (Δ_A − Δ_B = +0.26, all seeds), yet B still ends higher on final pass@1.
  - **GO/NO-GO:** needs Track S's sign, read when B_S at its pick finishes.
- **Track S: C_S unstable 2 of 2 attempts** (pre-registered reading). s-C-r2 was stopped by clause 2 at step 1,982 (loss 3.35 > 1.5 × 2.196), after a non-finite burst at 1,757–1,766.
  - **Exploratory, pending your call:** Cx (snapshot 452M) and Dx (merge of the 16 pre-instability snapshots). Measured with A_S and B_S, calibrated, and given Track S RL (`TRACK_S_C_RERUN.md`, 07:42, written before their numbers).
  - **Track S RL so far:** A_S 3e-5 0.209 → 0.899; A_S 1e-5 0.208 → 0.873; B_S 3e-5 0.948 → 0.973 (B_S at the ceiling).
- **Azure now:** only the A100 runs (Track S RL + measurements). The 4 T4s were **deallocated, not deleted**, at 07:50.
- **06:23.**
  - **s-C-r2 passed step 1,109 with no divergence**: loss 2.391 at 1,109; latest step 1,129; 1 non-finite step so far (591, skipped by the GradScaler). Attempt 1 on the 4090 was NaN from 1,109. The run can still diverge later, and the stability watch stays on. ETA ≈ 08:10. `cd_jobs_watch.sh` queues Track S RL for C_S and D_S when the merge is done.
  - **Second eviction fix.** An A100 power cut left `rl-s-A-lr1e-5`'s step-225 checkpoint with 0-byte files, and the resume crashed 3 times; the dispatcher had marked it failed for good. `rl.grpo` now skips such a checkpoint (and fsyncs before the rename, with a test). The job was reset and resumes from step 200.
  - **Track N: 53 of 63 done**; X1 seed 2 on the T4s; the last 9 jobs are **RUNNING** on Kaggle round 3.
- **06:03.**
  - **Track N: 50 of 63 runs done.** Kaggle round 2 delivered **24 of 24** (12 kernels, all COMPLETE 05:38–05:55, collected into `results/stage4/{wave2,kl}`; the kernels are public). 4 X1 runs (seeds 1–2) are on the Azure T4s until ≈ 07:15. The last 9 jobs (C × 6, D s0 3e-5, E50 s0 × 2) are in **Kaggle round 3** (5 kernels, queued) and held there; an idle Azure slot takes one back.
  - **The A100 was evicted at ≈ 05:50.**
    - The dispatcher restarted it, and the 3 Track S RL runs resumed from their checkpoints (steps 225–266 of 300).
    - The C_S chain was restarted by hand and `s-C-r2` resumed from its step-950 checkpoint (≈ 20 min lost). From now on `chain_watch.sh` restarts the chain automatically.
    - `s-C-r2` reaches the attempt-1 divergence point (step 1,109) at ≈ 06:25.
  - **Exploratory, not a result:** across 31 (arm × seed) points, ρ(Δ, pre-RL pass@1) = −0.96. The RL gain is almost entirely headroom, more than any flatness measure (|ρ| 0.62–0.90), so H3 must be read with that confound.
- **04:50 — the checkpoint repo refuses uploads** (`vivek008g/cooldown-rl-phase1-ckpts`: *403 Private storage limit reached*, from 04:38).
  - The C_S chain stopped at step 612 by design (3 failed pushes). It now runs with `--no_push` and has resumed from its checkpoint; the A100's disk survives a Spot eviction.
  - RL results no longer go through the Hub: the dispatcher copies each finished run's 5 result files from the VM into `results/stage4/azure/`.
  - **What this means:** final RL weights of runs finishing from now on stay on the VMs' disks (and in Kaggle outputs). Nothing is lost while the VMs exist.
  - **Needs your call (not done without you):** free Hub space (e.g. s-C's NaN weights and snapshots), make the repo public, or upgrade the plan. No Hub file was deleted.
- **04:20.**
  - **The Spot A100 was allocated at 03:36** (zone 2, HPC image, driver 580.196.11).
    - The C_S re-run started at 03:50, after two quick fixes: the pod-check GPU name (`POD_EXPECT_GPU`) and a missing `six` for the Kaggle CLI.
    - All 7 pod checks passed; the throughput warm-up gave **82,969 tok/s**, the same as the 4090.
    - `s-C-r2` tracks s-C closely: at step 280, loss 2.3804 on both; at step 320, 2.3084 vs 2.3078. A repeat divergence near step 1,109 is possible, and the stability watch stops it if so.
  - **Track S RL A_S (both LRs) and B_S 3e-5** have been running on 3 A100 slots since 03:52. They share the GPU with C_S, which drops to ≈ 34k tok/s; C_S's ETA is ≈ 07:50.
  - **All 12 Kaggle q-lanes are RUNNING (04:15)**: 24 Track N runs, ETA ≈ 06:00.
  - **crl-t4-03/04 were evicted again (≈ 04:10).** The dispatcher restarted them and resumed the earlier E05 runs from their checkpoints. The two E25 runs cut by this eviction are pinned to their own VMs, so they resume from checkpoint too.
- **03:35 (human asleep: "use your best decision to move forward"). Decisions taken:**
  - **6 southeastasia T4s deleted (02:55–03:02).** The human said yes after every result was verified. All 9 finished runs: VM files = Hub (sizes), the 5 result files in `results/stage4/azure/` = VM. File manifests are kept in `runs/azure-vm-archive/`; nothing else was kept, as the human asked.
  - **Spot A100 (southeastasia): no capacity.** Every attempt 03:01–03:33 failed with `Overconstrained(Zonal)AllocationRequest`. The size is offered in zones 2 and 3 only.
    - The launcher (`sea_launch.sh`) keeps trying until 03:55. After that it puts **6 new T4 RL workers** on that quota instead (HPC image, driver 580 preinstalled), so Track N RL can still finish by ≈ 09:00.
    - The A100 is tried again when Track N is done. **Track S (C_S re-run, D_S, measure, Track S RL) may therefore finish after 11:00.**
    - No RunPod money was spent ($4.50 balance). A 4090 fallback for C_S (≈ $2) waits for the human's yes.
  - **Kaggle round 2:** 12 kernels (`-qc`, `-qd`) hold the queue's last 24 jobs. An idle Azure T4 takes a held job back, and `tools/kaggle_q.py` then deletes that still-queued kernel. Round 1 (`-qa`, `-qb`) never left the queue and was deleted at 02:52 with no outputs.
  - **Colab:** no GPU on any account (usage limits).
- **Track S C_S diverged (needs your call).** Options: (1) re-run C_S from the re-warm checkpoint on a 4090, same recipe (≈ 1.7 h, ≈ $1.55; may diverge again at the same LR), then D_S + measure + calibrate (≈ +0.5 h, ≈ $0.45); (2) record C_S as diverged (a result: constant 3e-3 is unstable for 135M here) and, with a dated amendment, build D_S from the 9 finite snapshots (77M–277M tokens); (3) skip C_S/D_S and run Track S RL on A_S and B_S only. Measure A_S, B_S again with `--micro_batch 1` in any case (free GPU).
- **Azure VMs (human, 00:45): do not delete them.** The 10 VMs and their resource groups stay. `tools/azure_watchdog.py` only deallocates a VM once all its runs are finished and on the Hub (compute billing stops, disk and files kept, restart with `az vm start`); it never deletes anything.
- Kaggle: all six accounts run notebooks since 23:05 (vivekgupta008, gvivek008, vivekkkkgg, vivek00889, memcode, vivekkgg). Lane map: `configs/stage4/lanes.json` (63 jobs, each once). (No longer needed: the X1 copies on vivekgupta008 ran at 22:40 and freed its slots; wave2-d and seed-2 F were pushed there at 22:50. All 48 wave-2 runs + 9 X1 runs have a lane.)

- **§2.4 overflow:** settled by the human's Azure decision (23:35): no Kaggle queue wait remains, and no RunPod money is spent on RL.

Nothing right now. The next question comes only from the §2.4 RL-overflow rule (a run waiting ≥ 3 h in the Kaggle
queue, or quota short of the wave), with the probed 4090 step time and the per-run cost.

## Blocked

- **Pod S attempt 1 failed (2026-12-27 18:39 IST, recorded as required).**
  - **What happened:** `n3g83y3fz5dpnq` passed all 7 pod checks, then the re-warm job `s-stable` exited after 20 s with `Parent checkpoint was trained with a different config: ['data_id']`. The pod self-terminated 10 min later, as designed. Cost ≈ $0.35.
  - **Cause:** the converted SmolLM2 checkpoint (step 0) carries the `data_id` of the first Track S build. The D4 rebuild changed the task shards, so the id changed, and `train.pretrain`'s resume guard refused.
  - **Why the rehearsal missed it:** its fixture checkpoint was made on the same data. It now uses an old-build `data_id`.
  - **Fix:** `train/runpod_chain.restamp_step0` re-stamps the `data_id` of a converted checkpoint at **step 0 only** (it has trained on none of our data) and writes `restamp.json`. A checkpoint past step 0 is never touched (test).

- **Chrome closed at ≈ 17:45 IST (2026-12-27); both Colab runtimes died with it.** Lost: the pass@k results after the first 12 models (≈ 11 models, ≈ 1.5 h of free T4, never collected) and ≈ 20 min of seed-2 C's measurement. Fix: Chrome reopened 18:25; both jobs restarted with skip-if-done (measure) and only the uncollected models (pass@k). From now on Colab results are collected every ≈ 1 h. Cost: $0.

- **Failed first attempt, pods 2-4 (2026-12-27, recorded as required):** `seed1` (`urf4vlglxruygg`), `seed2`
  (`a9podngh0h0ymp`) and `seed0-b` (`r7gofa61uahash`) each died about a minute into their first job with
  `torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 6.00 GiB` in `pretrain.evaluate` (fp32 logits of
  32 × 1024 × 49,152 on top of ~19 GB of training memory on a **24 GB** RTX 4090; pod 1 had a 48 GB card). Cost ≈ $1.00.
  **Fix (`91da04e`):** evals run 8 rows per forward (identical values; test), the pod warm-up check runs real-size
  evals. The re-run pods passed.
- **Measurement step under-budgeted (my error):** `--measure_minutes 3` per model, but one model takes ≈ 12 min on a
  4090. Every seed has A and B complete; C has its trace on seeds 0 and 2 only; the other seven arms are missing. Finishing every arm needs
  ≈ 12 GPU-min × 27 models ≈ 5.4 h (≈ $4.90 on a 4090), or the free T4s at ≈ 3× the time.
- **Stage 4 pilot v1 failed at install (2026-12-27 ~10:30 IST, < 1 GPU-min):** `pip install transformers==4.57.6
  vllm==0.35.0` → `ResolutionImpossible` (vLLM 0.35.0 needs transformers 5.x; the T4 smoke had installed vLLM in a
  separate step, which brought transformers 5.25.1). Re-pushed as v2 with `vllm==0.35.0 transformers==5.25.1`, the
  exact pair the smoke's vLLM runs used.
- **Seed-0 D calibration** hit the 20-minute cap; D's pre-RL pass@k comes from its RL run's step-0 eval.

## Spend

Runpod balance **$6.64** at 21:45 IST (pod S running; $13.08 at 16:35 before pod M) (no pods; a $0.008/h residual storage charge). Phase 1 cap $50;
billed so far ≈ $17.

| Pod | What | Estimate | Running total | Billed |
| --- | --- | ---: | ---: | ---: |
| M | 21 models (3 by Colab) + recheck + interpolation + density (`runpod/PREFLIGHT_M.md`) | ≈ $5.80 | $5.80 | **≈ $4.54** (5.1 h; done 21:45) |
| S | Track S: re-warm → B_S, C_S → D_S → val → export → measure → calibrate A_S | ≈ $4.60 (was $3.50; 85k tok/s) | $10.40 | attempt 1 ≈ $0.35 (failed); attempt 2 running since 19:52 |
| Reserve | re-runs, or one RL overflow run after a timing probe (§2.4) | ≈ $3.78 | $13.08 | — |

Rule: before each pod, balance − estimate ≥ $1.00 (pod M: $13.08 − $5.80 = $7.28, OK).

**Budget ladder.** After pods M and S, every extra $5 buys ≈ N RL runs on a 4090. N is not known until a 10-step
timing probe runs (≈ $0.10). Guess: 3–5 runs per $5. First use: the X1 extension (9 runs), then wave-2 stragglers.

Earlier pods (all terminated): benchmark $0.44; failed first attempt ≈ $1.00; seed0-a ≈ $3.0; seed1 ≈ $4.8; seed2 ≈ $4.7; seed0-b ≈ $3.1.

## Quota used per account this week

Kaggle (30 GPU h each, refresh 2027-01-02 00:00 UTC): `vivekgupta008` ≈ 1.3 h + wave-1 part b (≈ 6 h);
`gvivek008` wave-1 part a (≈ 7.5 h). Left after wave 1 ≈ 22 h each. Wave 2: 24 runs (≈ 34 lane-hours, i.e.
≈ 17 session-hours on 2 × T4) if the picks agree, 48 if not (then the spec's cut order and next week).

## Next

- Wave 1 ends → `analysis/rl_lr_pick.py` (pre-registered rule) → STAGE4.md sweep table, curves, paired A–B, mixed groups.
- Wave 2 within 30 min of the pick: C, D, E50, E05, B′, E25, E10, F × seeds 0–2, both accounts, lanes of ≤ 6 runs.
- Pod M results land in `results/stage3/measure-pod/` (`tools/pull_pod_m.py` every 10 min); consistency check first.
- Track S data rebuilt → marker scan + leak check → pod S pre-flight → pod S.
- X1 Colab verification on seed-0 A and B (after pass@k), then X1 runs after wave 2; KL = 1e-3 after X1.
