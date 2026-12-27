# Pod M pre-flight (Stage 4 round 2 prompt §4.1): every row must be PASS before the pod exists

Written 2026-12-27 16:50 IST. **CODE_SHA = `fd4d264cc090c780a41f6a591a97b62fd7aa0558`**. All checks were free (laptop CPU); no pod existed while they ran.

| # | Check | Command | Proof | Result |
| --- | --- | --- | --- | --- |
| M1 | Full CPU suite | `.venv/bin/python -m unittest discover -s tests -q` at `fd4d264cc090c780a41f6a591a97b62fd7aa0558` | `Ran 133 tests in 410.399s` / `OK` | PASS |
| M2 | Pod-M plan end to end on tiny checkpoints: recheck → list (a model Colab already did is skipped) → interp → density (prereg + wide, both conditions) → every result pushed to a `file://` store → a restart skips finished steps; time guard stops before a new step | `tests.test_measure_pod` | `Ran 3 tests` / `OK` | PASS |
| M3 | Density task condition: counts draws meeting both conditions; adding it changes no loss delta; greedy task pass@1 is deterministic | `tests.test_measure.DensityTest` | OK | PASS |
| M4 | Plan (dry run): 49 steps = 1 recheck + 24 list models (in order; skip-if-done) + 3 interp + 9 prereg density + 12 wide density | `python -m train.measure_pod --dry_run` | 49 steps | PASS |
| M5 | Pod script: `POD_PLAN=measure` branch; missing env stops before anything runs; no traced line names a token | `tests.test_track_n_sh` | OK | PASS |
| M6 | Inputs public and checked: weights from `vivekgupta008/cooldown-phase1-n-s{0,1,2}-weights`, val_mix from `vivekgupta008/cooldown-phase1-n-valmix` (sha256 vs manifest), the same code path that ran on Colab for 13 pass@k + 2 measure models | `tools/colab_prerl.py` | Colab runs 2026-12-27 | PASS |
| M7 | Hub write probe on the pod before the first step (pod check 3/3) | `train/pod_checks.check_hf_write` | runs at pod start | on pod |

## Settings (pods' settings, unchanged)

val_mix 8 × 16 × 1024 (val seed 4242), micro-batch 4, 20 Hutchinson probes, 20 power iterations, σ {1e-3, 3e-3, 1e-2} × 20 draws (both conditions, task pass@1 on 64 problems), entropy/ECE on 2,000 examples, spectra summaries. Wide σ {0.03, 0.1, 0.3} × 10 draws. Interpolation 11 points.

## Money check before pod M

Runpod balance **$13.08** at 16:35 IST (console → Billing; no pods; a $0.008/h residual storage charge). Estimate: 23 list models × ≈ 15 min + recheck 15 min + interp ≈ 15 min + density ≈ 80 min + setup 15 min ≈ 6.5 h × $0.89 ≈ **$5.80**; `--max_hours 7.5` (≈ $6.70) is the hard guard. Balance − estimate = $7.28 ≥ $1.00: OK. Pod S (≈ $3.50) still fits after it ($3.78 left).

## Pod spec

1 × RTX 4090 On-Demand, `runpod/pytorch:3.1.1-cu1300-torch280-ubuntu2404`, 40 GB container disk, no volume. Env: `CODE_SHA=fd4d264cc090c780a41f6a591a97b62fd7aa0558`, `POD_PLAN=measure`, `POD_TAG=measure`, `HUB_REPO=vivek008g/cooldown-rl-phase1-ckpts`, `HF_TOKEN={{ RUNPOD_SECRET_hf_token }}`, `KAGGLE_API_TOKEN={{ RUNPOD_SECRET_kaggle_api_token }}`. The pod terminates itself when the plan ends (runpod/track_n.sh trap); I confirm in the console.
