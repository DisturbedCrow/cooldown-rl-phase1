# Launch-1 pre-flight (prompt §2): every row must be PASS before a pod exists

Written 2026-12-27 03:25 IST. **CODE_SHA = `3d1089ee39b460a6f8be5b472cd32421bc2f0cf0`** (the commit after all §2 code commits; this file is
documentation committed after it). All checks below were free: CPU on the laptop, the real Hub repo, the real Kaggle
API. No pod existed while they ran.

| # | Check | Command | Proof (output line) | Result |
| --- | --- | --- | --- | --- |
| 2.1a | Full CPU suite, 0 failures, 0 skips | `.venv/bin/python -m unittest discover -s tests -v` at merged master `0dfab0e` | `Ran 104 tests in 280.575s` / `OK` (0 skipped: the 7 "skipped" matches in the log are test names and log lines) | PASS |
| 2.1b | Config audit of every Stage 2/3 job | `.venv/bin/python configs/audit_track_n.py` (also `tests/test_audit.py`) | `AUDIT PASS: 31 jobs, every invariant holds` (table below) | PASS |
| 2.2 | Launch-1 chain rehearsal end to end on CPU (real entry points, `--rehearsal` changes only shape, token counts /10,000 and eval batches 2) | `.venv/bin/python -m unittest tests.test_rehearsal` | `Ran 1 test in 117.422s` / `OK`: sweep (4) → `lr_pick` with the clause-3 amendment → stable resumes the winner → pod "dies" at step 140 → local runs deleted → second run pulls from the `file://` store, skips the finished sweep runs, resumes stable at step 140 → 320 → arms B, C (C writes 20 snapshots) → `train/merge.py` D → full-val final eval on every job → artefacts in the store → `hub_pull` restores → `collect_results` → `fig_stage2` renders stage2_sweep, stage2_stable_seed0, stage3_arms_seed0, stage3_merge_seed0 | PASS |
| 2.3 | Resume with raised `total_tokens` = one uninterrupted run | `tests.test_pretrain.PreflightPretrainTest.test_resume_with_raised_total_tokens_equals_one_uninterrupted_run` | 60 steps at X then resume with 2X: weights equal a 120-step run (atol 1e-6), 121 log lines | PASS |
| 2.4a | Pod start checks run in the prescribed order and stop at the first failure | `.venv/bin/python -m unittest tests.test_pod_checks` | `Ran 7 tests` / `OK`: all 7 pass in order; 2 GPUs or an A100 stop at check 1; an unwritable repo stops at 3 before Kaggle is called; a wrong manifest stops at 4; a hash mismatch at 5; a slow warm-up at 7 | PASS |
| 2.4b | Kaggle token reads the data kernel (manifest only) | `kaggle kernels output vivekgupta008/cooldown-phase1-s1-data-n/1 --file-pattern 'manifest\.json$'` | `identical file list+hashes: True` against `results/stage1/N-manifest.json` (16 shards: train 1.2B, val_mix 20M, val_fwe 5M tokens). **Bug found and fixed:** without `/1` the CLI serves version 2, the public quick-save, which has no outputs | PASS |
| 2.4c | Hugging Face token writes the private repo | real-Hub test of `train/hub_store.py` with token `rl-cooldown` (fine-grained, `repo.write` on vivek008g) | push 4 files → re-push skips `ckpt.pt` and the snapshot (sha256 match) → pull byte-identical → `pod check 3: (True, 'wrote and deleted runs/_probe/probe.txt')` → test folder deleted → `private: True`. **Bug found and fixed:** the "folder does not exist" 404 arrives lazily, so every new job's first push would have failed (regression test `HubStoreLazy404Test`) | PASS |
| 2.4d | Pod script refuses to start without its environment and never echoes a token | `tests.test_track_n_sh` | missing `KAGGLE_API_TOKEN` → exit 2 `MISSING ENV`, token value absent from output; no line after `set -x` mentions a token variable | PASS |
| 2.5 | Hub push never stalls training; 3 consecutive failures stop the chain | `tests.test_chain` | push runs in a background thread; 2 failures then success → `failures 0, fatal False`; store made read-only mid-run → `failure == "push_failed"`, trainer stopped by SIGTERM with a clean checkpoint, training continued while pushes failed | PASS |
| 2.6 | Disk plan | `free_sweep_disk` (rehearsal asserts only the winner's sweep checkpoint stays local, and only after the store holds identical copies) | checkpoint 0.972 GB (81,032,320 params, fp32 + 2 Adam moments), snapshot 0.162 GB, D 0.324 GB. Peak on pod 1 ≈ data 2.45 + 4 sweep ckpts during the sweep 3.9, then winner + stable + B + C 3.9 + C's 20 snapshots 3.24 + D 0.32 + pip/compile cache ~3 ≈ **13 GB** of 40 GB | PASS |
| 2.7 | Fallback pre-registered, dated, before the run | `configs/stage2/LR_SWEEP_PREREG.md` amendment 6 (`400e54b`, 2026-12-27 01:10 IST) | all four sweep checkpoints stay in the repo; a failed seed-0 stable run starts no arms; fallback = next-largest stable LR's sweep checkpoint into stable, after the human's yes | PASS |
| 2.8 | Dry run | `python -m train.runpod_chain --plan launch1 --hub_repo vivek008g/cooldown-rl-phase1-ckpts --pod_tag seed0-a --dry_run` | 1,500,000,000 tokens, 2.37 h at 176k tok/s, $2.11 before setup (table below) | PASS |
| 2.9 | Pod spec | Docker Hub tag API; Runpod console | `runpod/pytorch:3.1.1-cu1300-torch280-ubuntu2404` **active** (updated 2026-12-22); RTX 4090 On-Demand $0.89/h available; secrets `hf_token` and `kaggle_api_token` exist (added by the human); env references `{{ RUNPOD_SECRET_hf_token }}`, `{{ RUNPOD_SECRET_kaggle_api_token }}`; container disk **40 GB** (deviation from PLAN's 30 GB: check 2 needs 25 GB free after pip installs; +$0.001/h) | PASS |

**Money check before pod 1:** Runpod balance **$9.56** (billed so far $0.44: the benchmark pod plus $0.03 since).
Pod 1 estimate $2.50 → round total $2.50 ≤ $5, Phase 1 total $2.94 ≤ $50. OK.

## Dry run, launch 1 (pod seed0-a)

| Job | Phase | From | Tokens to train | Minutes at 176k | Repo path |
| --- | --- | --- | ---: | ---: | --- |
| n-sweep-lr1e-3-s0 | sweep | scratch | 100,000,000 | 9.5 | `runs/n-sweep-lr1e-3-s0/` |
| n-sweep-lr2e-3-s0 | sweep | scratch | 100,000,000 | 9.5 | `runs/n-sweep-lr2e-3-s0/` |
| n-sweep-lr4e-3-s0 | sweep | scratch | 100,000,000 | 9.5 | `runs/n-sweep-lr4e-3-s0/` |
| n-sweep-lr1e-3-s1 | sweep | scratch | 100,000,000 | 9.5 | `runs/n-sweep-lr1e-3-s1/` |
| n-s0-stable | stable | sweep run at the pick | 700,000,000 | 66.3 | `runs/n-s0-stable/` |
| n-s0-B | arms | n-s0-stable | 200,000,000 | 18.9 | `runs/n-s0-B/` |
| n-s0-C | arms | n-s0-stable | 200,000,000 | 18.9 | `runs/n-s0-C/` |
| n-s0-D | merge | uniform average of n-s0-C's 20 snapshots | 0 | - | `runs/n-s0-D/` |

Not included in the training hours: setup (~15 min), one compile warm-up per job (~1-1.5 min), full-val pass per job (~1 min), merge + snapshot evals (~5 min). Pod 2 (`--plan seed --seed 1`): 1,200,000,000 tokens,
1.89 h, $1.69 before setup.

## Config audit (configs/audit_track_n.py)

| name | seed | peak_lr | warmup_tokens | total_tokens | decay_start_tokens | decay_shape | decay_floor | shape | mb x accum | fused | compile | eval_every_tokens | eval_batches | final_eval | snapshots |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| n-sweep-lr1e-3-s0 | 0 | 0.001 | 8,000,000 | 100,000,000 | - | - | - | nano_50m | 32x4 | True | True | 10,000,000 | 20 | full val (all tokens) | 0 |
| n-sweep-lr2e-3-s0 | 0 | 0.002 | 8,000,000 | 100,000,000 | - | - | - | nano_50m | 32x4 | True | True | 10,000,000 | 20 | full val (all tokens) | 0 |
| n-sweep-lr4e-3-s0 | 0 | 0.004 | 8,000,000 | 100,000,000 | - | - | - | nano_50m | 32x4 | True | True | 10,000,000 | 20 | full val (all tokens) | 0 |
| n-sweep-lr1e-3-s1 | 1 | 0.001 | 8,000,000 | 100,000,000 | - | - | - | nano_50m | 32x4 | True | True | 10,000,000 | 20 | full val (all tokens) | 0 |
| n-s0-stable | 0 | FROM_SWEEP | 8,000,000 | 800,000,000 | - | - | - | nano_50m | 32x4 | True | True | 10,000,000 | 20 | full val (all tokens) | 0 |
| n-s1-stable | 1 | FROM_SWEEP | 8,000,000 | 800,000,000 | - | - | - | nano_50m | 32x4 | True | True | 10,000,000 | 20 | full val (all tokens) | 0 |
| n-s2-stable | 2 | FROM_SWEEP | 8,000,000 | 800,000,000 | - | - | - | nano_50m | 32x4 | True | True | 10,000,000 | 20 | full val (all tokens) | 0 |
| n-s0-B | 0 | FROM_SWEEP | 8,000,000 | 1,000,000,000 | 800,000,000 | linear | 0.0 | nano_50m | 32x4 | True | True | 10,000,000 | 20 | full val (all tokens) | 0 |
| n-s0-Bp | 0 | FROM_SWEEP | 8,000,000 | 1,000,000,000 | 800,000,000 | 1-sqrt | 0.0 | nano_50m | 32x4 | True | True | 10,000,000 | 20 | full val (all tokens) | 0 |
| n-s0-C | 0 | FROM_SWEEP | 8,000,000 | 1,000,000,000 | - | - | - | nano_50m | 32x4 | True | True | 10,000,000 | 20 | full val (all tokens) | 20 |
| n-s0-F | 0 | FROM_SWEEP | 8,000,000 | 1,000,000,000 | 800,000,000 | linear | 0.1 | nano_50m | 32x4 | True | True | 10,000,000 | 20 | full val (all tokens) | 0 |
| n-s0-E05 | 0 | FROM_SWEEP | 8,000,000 | 1,000,000,000 | 990,000,000 | linear | 0.0 | nano_50m | 32x4 | True | True | 10,000,000 | 20 | full val (all tokens) | 0 |
| n-s0-E10 | 0 | FROM_SWEEP | 8,000,000 | 1,000,000,000 | 980,000,000 | linear | 0.0 | nano_50m | 32x4 | True | True | 10,000,000 | 20 | full val (all tokens) | 0 |
| n-s0-E25 | 0 | FROM_SWEEP | 8,000,000 | 1,000,000,000 | 950,000,000 | linear | 0.0 | nano_50m | 32x4 | True | True | 10,000,000 | 20 | full val (all tokens) | 0 |
| n-s0-E50 | 0 | FROM_SWEEP | 8,000,000 | 1,000,000,000 | 900,000,000 | linear | 0.0 | nano_50m | 32x4 | True | True | 10,000,000 | 20 | full val (all tokens) | 0 |
| n-s1-B | 1 | FROM_SWEEP | 8,000,000 | 1,000,000,000 | 800,000,000 | linear | 0.0 | nano_50m | 32x4 | True | True | 10,000,000 | 20 | full val (all tokens) | 0 |
| n-s1-Bp | 1 | FROM_SWEEP | 8,000,000 | 1,000,000,000 | 800,000,000 | 1-sqrt | 0.0 | nano_50m | 32x4 | True | True | 10,000,000 | 20 | full val (all tokens) | 0 |
| n-s1-C | 1 | FROM_SWEEP | 8,000,000 | 1,000,000,000 | - | - | - | nano_50m | 32x4 | True | True | 10,000,000 | 20 | full val (all tokens) | 20 |
| n-s1-F | 1 | FROM_SWEEP | 8,000,000 | 1,000,000,000 | 800,000,000 | linear | 0.1 | nano_50m | 32x4 | True | True | 10,000,000 | 20 | full val (all tokens) | 0 |
| n-s1-E05 | 1 | FROM_SWEEP | 8,000,000 | 1,000,000,000 | 990,000,000 | linear | 0.0 | nano_50m | 32x4 | True | True | 10,000,000 | 20 | full val (all tokens) | 0 |
| n-s1-E10 | 1 | FROM_SWEEP | 8,000,000 | 1,000,000,000 | 980,000,000 | linear | 0.0 | nano_50m | 32x4 | True | True | 10,000,000 | 20 | full val (all tokens) | 0 |
| n-s1-E25 | 1 | FROM_SWEEP | 8,000,000 | 1,000,000,000 | 950,000,000 | linear | 0.0 | nano_50m | 32x4 | True | True | 10,000,000 | 20 | full val (all tokens) | 0 |
| n-s1-E50 | 1 | FROM_SWEEP | 8,000,000 | 1,000,000,000 | 900,000,000 | linear | 0.0 | nano_50m | 32x4 | True | True | 10,000,000 | 20 | full val (all tokens) | 0 |
| n-s2-B | 2 | FROM_SWEEP | 8,000,000 | 1,000,000,000 | 800,000,000 | linear | 0.0 | nano_50m | 32x4 | True | True | 10,000,000 | 20 | full val (all tokens) | 0 |
| n-s2-Bp | 2 | FROM_SWEEP | 8,000,000 | 1,000,000,000 | 800,000,000 | 1-sqrt | 0.0 | nano_50m | 32x4 | True | True | 10,000,000 | 20 | full val (all tokens) | 0 |
| n-s2-C | 2 | FROM_SWEEP | 8,000,000 | 1,000,000,000 | - | - | - | nano_50m | 32x4 | True | True | 10,000,000 | 20 | full val (all tokens) | 20 |
| n-s2-F | 2 | FROM_SWEEP | 8,000,000 | 1,000,000,000 | 800,000,000 | linear | 0.1 | nano_50m | 32x4 | True | True | 10,000,000 | 20 | full val (all tokens) | 0 |
| n-s2-E05 | 2 | FROM_SWEEP | 8,000,000 | 1,000,000,000 | 990,000,000 | linear | 0.0 | nano_50m | 32x4 | True | True | 10,000,000 | 20 | full val (all tokens) | 0 |
| n-s2-E10 | 2 | FROM_SWEEP | 8,000,000 | 1,000,000,000 | 980,000,000 | linear | 0.0 | nano_50m | 32x4 | True | True | 10,000,000 | 20 | full val (all tokens) | 0 |
| n-s2-E25 | 2 | FROM_SWEEP | 8,000,000 | 1,000,000,000 | 950,000,000 | linear | 0.0 | nano_50m | 32x4 | True | True | 10,000,000 | 20 | full val (all tokens) | 0 |
| n-s2-E50 | 2 | FROM_SWEEP | 8,000,000 | 1,000,000,000 | 900,000,000 | linear | 0.0 | nano_50m | 32x4 | True | True | 10,000,000 | 20 | full val (all tokens) | 0 |

AUDIT PASS: 31 jobs, every invariant holds

## Pods 2-4 (complete Phase 1, human instruction 2026-12-27 ~04:15 IST): code `b0bfef465658b2faa73f189549fe017626215340`

Added since pod 1: `--arms` (B, C, D first, then B′, F, E05-E50), `--plan arms`, a time-capped post stage
(pre-RL measurements of every finished arm, pass@k calibration sweeps on A, B, C, D), fp16 export to private Kaggle
datasets, the `smollm2_135m` norm eps (Track S only). Checked on a **Colab T4** before any pod runs it
([colab/gpu_check.ipynb](../colab/gpu_check.ipynb), opened from GitHub; Drive was full):

| Check | Result |
| --- | --- |
| `tools/gpu_smoke.py` at `81124ea` and at `b0bfef4`: train on CUDA (fp16, fused AdamW, torch.compile), branch B and C, merge D with full val, `analysis.measure.run --smoke` on A-D, `rl.calibrate` (hf, real tokenizer) | ALL PASS (both commits) |
| Launch-1 rehearsal on the T4 (`tests.test_rehearsal`, CUDA) at `81124ea` | OK (277 s) |
| post stage, export, merge, chain tests on the T4 at `81124ea` | 1 failure: the read-only-store push test, because Colab runs as root and root ignores file permissions (a test artefact). Fixed in `b0bfef4` (outage simulated in code) |
| chain, post stage, export tests on the T4 at `b0bfef4` | OK (8 tests) |
| Local CPU suite | 107 tests OK at `81124ea`; changed test files rerun at `b0bfef4` |
