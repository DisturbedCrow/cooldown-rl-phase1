# Cooldown vs RL trainability — Phase 1

The [experiment spec](EXPERIMENT_SPEC.md) is frozen before RL results. [STATUS.md](STATUS.md) tracks live runs and blockers; [STAGE0_REPORT.md](STAGE0_REPORT.md) separates measured results from estimates.

Stage 0 currently uses private Kaggle T4 ×2 kernels. The two account tokens live only in ignored `kaggle_harness/accounts.yaml` (mode 600). The local harness test runs with `.venv/bin/python -m unittest discover -s tests -v`.

Kernels are generated with a Git SHA and clone that exact revision. `kaggle_harness/push_job.py` refuses dirty code so the uploaded script and pinned repository stay aligned.

## Reports and review packs

| Phase | Report | Review pack (same pages as Notion) |
| --- | --- | --- |
| 1.6, Papers A and B plus 1.7B readiness | [docs/PHASE16.md](docs/PHASE16.md) | [docs/phase16/review/ab/](docs/phase16/review/ab/a00_start_here.md) |
| 1.6, Paper C | [docs/PHASE16.md](docs/PHASE16.md) | [docs/phase16/review/c/](docs/phase16/review/c/c00_start_here.md) |
| 1.5 | [docs/PHASE15.md](docs/PHASE15.md) | [docs/phase15/review/](docs/phase15/review/00_start_here.md) |
| 1 | [docs/REVIEW.md](docs/REVIEW.md) | [docs/review/](docs/review/) |

Figures are in `analysis/phase16/fig/` and `analysis/phase16/fig/review/`, and the numbers come from the scripts in `analysis/phase16/`. Rebuild the Phase 1.6 packs with `.venv/bin/python tools/build_review16.py`.
