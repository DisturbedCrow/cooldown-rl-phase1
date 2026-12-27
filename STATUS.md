# Phase 1 status

Updated: 2026-12-27 12:55 (Asia/Kolkata). Narrative version with figures: [docs/UPDATES.md](docs/UPDATES.md) (mirrored to Notion).

## Done since last update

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

## Running now (kernel ids, account, ETA)

Stage 4 RL-LR sweep, wave 1: all 18 runs ({3e-6, 1e-5, 3e-5} × A, B × seeds 0-2, 300 steps each), pushed
2026-12-27 12:50 IST. Pick rule pre-registered first: `configs/stage4/RL_LR_PREREG.md`. Each session runs one lane per
T4, one run after another (≈ 85 min per run).

- (both queued at 13:20 IST) `gvivek008/cooldown-phase1-s4-sweep-w1a` (2 × T4): GPU 0 = A, GPU 1 = B; seed 0 at 1e-5 (resumes the pilot),
  3e-6, 3e-5, then seed 1 at 1e-5, 3e-6. ≈ 7.5 h after it leaves the queue.
- `vivekgupta008/cooldown-phase1-s4-sweep-w1b` (2 × T4): seed 1 at 3e-5, then seed 2 at 1e-5, 3e-6, 3e-5. ≈ 6 h.

Free Colab T4s (Chrome, two of the human's Google accounts; no Kaggle quota, no money), started 14:35 IST:

- `colab/prerl_passk.ipynb` (account guptavivek… Gmail): pre-RL pass@k on the frozen tasks for all 30 models
  (512 test problems × 64 samples, k = 1..64, + greedy). ≈ 520 s per model → ETA ≈ 19:10 IST. First result: seed-0 A
  mul 3 pass@1 0.261, sort 8 0.207 (pilot step-0 eval on the same problems: 0.229 overall).
- `colab/prerl_measure.ipynb` (account Memcode Gmail): the 24 measurements the pods' 3-minute cap skipped (C, D,
  E05–E50, B′, F), `--micro_batch 2` (the first try ran out of memory on the 15 GB T4 at the pods' 4). Several hours.
- The vivekgupta0… Gmail has no free Colab GPU left today. Results come back as one downloaded text file per batch
  (`tools/colab_collect.py`), with the human's permission.

## Blocked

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

## Needs human decision

1. **Solution density is saturated at the pre-registered σ.** At σ ∈ {1e-3, 3e-3, 1e-2} the largest loss increase
   over 20 draws is 0.0018 nats against the 0.105 threshold, so every arm reads 1.0 and H3 cannot use it. Options:
   (a) add σ ∈ {0.03, 0.1, 0.3} as a dated amendment, keeping the pre-registered σ in the report; (b) keep the
   pre-registered σ and report "saturated at 50M". Also, the implementation checks only the val-loss condition, not
   the spec's "≥ 90% of task pass@1". Nothing has been changed.
2. **Money.** Runpod balance **$3.08** at 12:06 IST, with nothing running. That covers neither Track S (≈ $3.50) nor
   the missing measurements on a 4090 (≈ $4.90). The measurements can instead run on free Kaggle T4s (≈ 3× slower,
   ≈ 15 GPU-h, competing with RL for quota). A top-up of ≈ $5 runs Track S; ≈ $10 runs both on Runpod.
3. **Exploratory SmolLM2 RL.** Off-the-shelf SmolLM2-135M (3-shot) has no cell in the calibration band (best pass@1
   0.047). Drop it (Track S is the controlled version) or run it on the easiest cells, labelled out of band.
4. **Answer marker for Track S.** At launch 1 you chose to keep `####`, before the Hub scan existed. The scan shows
   `####` is a heading in 16% of FineMath-4+ documents (6 lines each on average), so by the reviewers' Q5 rule Track S
   should switch to the rarest candidate: `Final answer:` (0.5 per 10k documents) or `>>>>` (1.0 per 10k). Track N
   keeps `####` either way (0 hits in FineWeb-Edu). Switching costs ≈ 1 h of free CPU, as Track S is not tokenized yet.

## Spend

Runpod balance **$3.08** at 2026-12-27 12:06 IST, no pods running ($6.56 at 09:48 IST − $3.48 billed since). Phase 1 cap $50.

| Item | Estimate | Billed |
| --- | ---: | ---: |
| Stage 0b benchmark pod | — | $0.44 |
| Failed first attempt, pods 2-4 | — | ≈ $1.00 |
| Pod 1 seed0-a: sweep → stable s0 → B, C → D | $2.70 | ≈ $3.0 (to 01:09 UTC) |
| Pod 2 seed1: stable → B, C, D, B′, F, E05-E50 → export → measure | $4.40 | ≈ $4.8 (00:53-06:12 UTC) |
| Pod 3 seed2: same | $4.40 | ≈ $4.7 (00:54-06:07 UTC) |
| Pod 4 seed0-b: B′, F, E05-E50 → export s0 → measure s0 → calibrate s0 | $3.20 | ≈ $3.1 (to 04:15 UTC) |
| Track S (if the balance allows) | $3.50 | — |

Per-pod amounts are hours × $0.90/h from the chain logs; the balance is the billed figure.

## Quota used per account this week

Kaggle: `vivekgupta008` ≈ 1.3 / 30 GPU h (RL smoke 51 min, pilot 20 min) + wave-1 session ≈ 6 h; `gvivek008`
0 / 30 + wave-1 session ≈ 7.5 h. Refresh 2027-01-02 00:00 UTC. Wave 2 (other arms at the two picked LRs, ≈ 16-32
runs) fits the remaining ≈ 45 h.

## Next 48 h

- Wave 1 ends → collect, apply the pre-registered pick (best mean pass@1 at step 300, per arm) → RL-LR sweep table and
  curves → STAGE4.md, UPDATES, Notion.
- Wave 2: C, D, B′, F, E05-E50 × seeds 0-2 at both picks (both accounts, lanes of ≈ 6 runs).
- Track S, the missing measurements and the open decisions wait for the human.
