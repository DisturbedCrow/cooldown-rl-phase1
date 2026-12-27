# Phase 1 status

Updated: 2026-12-27 10:05 (Asia/Kolkata). Narrative version with figures: [docs/UPDATES.md](docs/UPDATES.md) (mirrored to Notion).

## Done since last update

- **G1 PASSED** on three seeds (`analysis/STAGE3.md`, `analysis/fig/stage3_g1.png`): C − B = 0.1538 / 0.1557 / 0.1541
  nats on full val_mix, std of C over seeds 0.0037 (rule: ≥ 3× std, i.e. 0.011); B < A on every seed. RL may start.
- **All Track N arms trained for seeds 0-2 except E05-E50 on seeds 1-2** (running): A 3.268, B 3.083, B′ 3.079,
  F 3.089, C 3.238, D 3.103 (means over seeds; every run 0 non-finite steps). Seed-0 dose-response: 5% of decay buys
  42% of B's gain, 10% buys 57%, 50% buys 89%.
- **Calibration (seed 0, pre-registered band on A) froze the Stage 4 task config**: 3-digit multiplication + 8-item
  sorting, `configs/stage4/task_config_track_n.json`. Pre-RL pass@1 on those cells: A 0.23 / 0.26, B 0.60 / 0.78,
  C 0.35 / 0.43.
- **Pre-RL measurements, seed 0 (partial):** B's Hessian trace 1356 vs A 1018 / C 1011; λ_max B 9.19 vs A 8.20.
- Pods `seed0-a` (ended 01:09 UTC, status ok) and `seed0-b` (ended 04:15 UTC, status ok) terminated themselves.
- Seed-0 weights of all 10 arms exported to the private Kaggle dataset `vivekgupta008/cooldown-phase1-n-s0-weights`.
- Stage 4 pilot pushed: `vivekgupta008/cooldown-phase1-s4-pilot-n-s0` (GRPO, vLLM, A and B at RL LR 1e-5, 15 min
  each, resumable so the full runs continue from it).

## Running now (kernel ids, account, ETA)

- **Pod `seed1`** (`95qq2bevthrbfm`) and **pod `seed2`** (`21yn6rc90awvwm`): E05-E50 for their seed → export → measure
  (3 min/model cap). ETA ≈ 06:15 UTC, then they terminate themselves.
- Kaggle `vivekgupta008/cooldown-phase1-s4-pilot-n-s0` (2 × T4): Stage 4 pilot.
- Kaggle `vivekgupta008/cooldown-phase1-s1-marker-scan` (CPU): still running.

## Blocked

- **Failed first attempt, pods 2-4 (2026-12-27, recorded as required):** `seed1` (`urf4vlglxruygg`), `seed2`
  (`a9podngh0h0ymp`) and `seed0-b` (`r7gofa61uahash`) each died about a minute into their first job with
  `torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 6.00 GiB` in `pretrain.evaluate` (fp32 logits of
  32 × 1024 × 49,152 on top of ~19 GB of training memory on a **24 GB** RTX 4090; pod 1 had a 48 GB card). Cost ≈ $1.00.
  **Fix (`91da04e`):** evals run 8 rows per forward (identical values; test), the pod warm-up check runs real-size
  evals. The re-run pods passed.
- **Measurement step under-budgeted (my error):** `--measure_minutes 3` per model, but one model takes ≈ 12 min on a
  4090. Seed 0 has A and B complete and C's trace only; seeds 1-2 will have the same. Finishing every arm needs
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
2. **Money.** Balance $6.56 at 09:48 IST; pods `seed1` + `seed2` need ≈ $3.40 more, which leaves ≈ $3.10. That does
   not cover both Track S (≈ $3.50) and the missing measurements (≈ $4.90). A top-up of ≈ $5 runs Track S; ≈ $10
   runs both.
3. **Exploratory SmolLM2 RL.** Off-the-shelf SmolLM2-135M (3-shot) has no cell in the calibration band (best pass@1
   0.047). Drop it (Track S is the controlled version) or run it on the easiest cells, labelled out of band.

## Spend

Runpod balance **$6.56** at 2026-12-27 09:48 IST ($18.91 at 04:20 IST − $12.35 billed since). Phase 1 cap $50.

| Item | Estimate | Billed |
| --- | ---: | ---: |
| Stage 0b benchmark pod | — | $0.44 |
| Failed first attempt, pods 2-4 | — | ≈ $1.00 |
| Pod 1 seed0-a: sweep → stable s0 → B, C → D | $2.70 | ≈ $3.0 (to 01:09 UTC) |
| Pod 2 seed1: stable → B, C, D, B′, F, E05-E50 → export → measure | $4.40 | running |
| Pod 3 seed2: same | $4.40 | running |
| Pod 4 seed0-b: B′, F, E05-E50 → export s0 → measure s0 → calibrate s0 | $3.20 | ≈ $3.1 (to 04:15 UTC) |
| Track S (if the balance allows) | $3.50 | — |

Per-pod amounts are hours × $0.90/h from the chain logs; the balance is the billed figure.

## Quota used per account this week

Kaggle: `vivekgupta008` ≈ 0.9 / 30 GPU h (RL smoke, 51 min) + the pilot; `gvivek008` 0.00 / 30. Refresh 2027-01-02 00:00 UTC.

## Next 48 h

- Pilot result → full Stage 4 RL-LR sweep on seed-0 A and B ({3e-6, 1e-5, 3e-5}, 300 steps, 2 runs per Kaggle
  session, ≈ 6 h each), then the other arms at the best A and best B LR, in the pre-registered order.
- Pods `seed1`/`seed2` end → collect, figures (E arms on three seeds), STAGE3 update, Notion.
- Track S and the remaining measurements once the human decides on money and on density.
