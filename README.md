# Cooldown vs RL trainability — Phase 1

The [experiment spec](EXPERIMENT_SPEC.md) is frozen before RL results. [STATUS.md](STATUS.md) tracks live runs and blockers; [STAGE0_REPORT.md](STAGE0_REPORT.md) separates measured results from estimates.

Stage 0 currently uses private Kaggle T4 ×2 kernels. The two account tokens live only in ignored `kaggle_harness/accounts.yaml` (mode 600). The local harness test runs with `.venv/bin/python -m unittest discover -s tests -v`.

Kernels are generated with a Git SHA and clone that exact revision. `kaggle_harness/push_job.py` refuses dirty code so the uploaded script and pinned repository stay aligned.
