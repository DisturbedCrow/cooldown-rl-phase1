# Pod S pre-flight (Stage 4 round 2 prompt §4.2): every row must be PASS before the pod exists

Written 2026-12-27 17:45 IST. **CODE_SHA = `12ea542ebe358d7d1f54b6c94b53f21e7d8f8d65`**. All checks free (laptop CPU, real Kaggle API); no pod existed.

| # | Check | Command | Proof | Result |
| --- | --- | --- | --- | --- |
| S1 | Full CPU suite | `.venv/bin/python -m unittest discover -s tests -q` at `12ea542ebe358d7d1f54b6c94b53f21e7d8f8d65` | `Ran 141 tests in 428.115s` / `OK` | PASS |
| S2 | Track S chain rehearsal on CPU with the converted-checkpoint loader: re-warm (resumes the fixture "converted" checkpoint at step 0) → s-B, s-C (20 snapshots) → s-D merge → full val → artefacts in the store | `tests.test_tracks_plan` | OK | PASS |
| S3 | Rebuilt data readable with the pod's Kaggle token; manifest identical | `kaggle kernels output gvivek008/cooldown-phase1-s1-data-s-final/1 --file-pattern manifest` | `identical file list+hashes: True` vs `results/stage1/S-manifest-final.json` | PASS |
| S4 | Data rebuilt with `Final answer:`, leak check 0, marker scan | `analysis/STAGE1.md` § Track S answer marker | 483,000 train questions, 0 outside train; 20/20 task samples end in `Final answer:` | PASS |
| S5 | Post steps for Track S use its marker: calibration passes `--marker "Final answer:"` (Track N does not); measurement entropy examples use the S marker; micro-batch 2 for 135M on 24 GB | `tests.test_post_stage` | OK | PASS |
| S6 | Pod start checks (GPU, disk, Hub write, Kaggle read, data sha256, eval token counts, 20-step warm-up ≥ 70k tok/s) | `train/pod_checks.run_all` with `TRACK_S_CHECKS` (now pointing at the rebuilt data) | runs at pod start | on pod |

Not changed: `configs/stage3/track_s.json` (micro-batch 16 × accum 16, peak LR 3e-3, 52.4M-token re-warm, 0.5B per branch, 20 snapshots for D), as committed before the rebuild.

## Plan and money

`POD_PLAN=tracks`, `POST_ARGS="--export_seeds s --measure_seeds s --measure_minutes 20 --calibrate_seed s --calibrate_minutes 20"`.
Training 1,052,428,800 tokens at the benchmarked 85,184 tok/s (smollm2_135m, mb 16, compile; `analysis/STAGE0B_RUNPOD.md`) ≈ 3.4 h, + setup 15 min + export 10 min + measurement ≤ 4 × 20 min + calibration ≤ 20 min ≈ **5.2 h × $0.89 ≈ $4.60** (above the round-2 plan's $3.50; recorded).

Balance check: see STATUS.md → Spend (read from the console right before deploying).

## Attempt 1 failed; amendment for attempt 2 (2026-12-27 19:45 IST): **CODE_SHA = `134fe188db1f1a3cbd84997dc51943e93754abfc`** (full suite: 142 tests OK)

**Attempt 1:**
- **Pod:** `n3g83y3fz5dpnq`, code `12ea542`.
- **Pod checks:** 7/7 PASS (warm-up 82,978 tok/s).
- **Failure:** `s-stable` exited with code 1 after 20 s: `Parent checkpoint was trained with a different config: ['data_id']`.
- **Cause:** the converted checkpoint's config holds the first Track S build's `data_id`. The rebuild changed the task shards, so `data_id` (a hash over every train shard) changed too.
- **Cost:** ≈ $0.35 (the pod self-terminated after the 10-minute grace).

**New and changed rows:**

| # | Check | Command | Proof | Result |
| --- | --- | --- | --- | --- |
| S2' | Rehearsal now starts from a converted checkpoint carrying an **old-build data_id**, as the real one does; the chain re-stamps it at step 0 and completes | `tests.test_tracks_plan` | `re-stamped the step-0 converted checkpoint's data_id`, then s-stable, s-B, s-C, s-D all return 0 | PASS |
| S7 | A checkpoint past step 0 is never re-stamped | `tests.test_tracks_plan.RestampTest` | OK | PASS |
