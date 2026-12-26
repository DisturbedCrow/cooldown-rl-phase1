# Phase 1 status

Updated: 2026-12-26 17:10 (Asia/Kolkata). Narrative version with figures: [docs/UPDATES.md](docs/UPDATES.md).

## Done since last update

- Recovered the second agent session's (Duet) Kaggle runs and merged its patch unchanged (`dfae509`): vLLM 0.35.0 works on T4 in a fresh process (1,231 tok/s, 64 prompts); a real 2-kernel checkpoint-resume chain passed (step 30 -> 60, 0 non-finite).
- Stage 0 closed; `STAGE0_REPORT.md` rewritten with the budget at measured speed (168 vs 51 single-T4 hours for pretraining).
- Stage 1 code: `tasks/gen.py`, `tasks/verify.py`, `data/build.py`, generic `kaggle_harness/job_run.py`. Smoke builds green on both accounts.
- Stage 2/3 code: periodic val eval, branching from a stable checkpoint, fp16 snapshots, data identity by manifest, `train/run_pair.py` (two arms per session). 12/12 CPU tests pass on Kaggle at `c60f941`.
- Figures regenerable from committed logs: `analysis/figures.py`.

## Running now (kernel ids, account, ETA)

- `vivekgupta008/cooldown-phase1-s1-data-n` — Track N data (CPU), ETA ~2–4 h.
- `gvivek008/cooldown-phase1-s1-data-n` — same build for the second account's seeds; hashes must match.
- `gvivek008/cooldown-phase1-s1-data-s` — Track S data (CPU), ETA ~1.5–3 h.
- `vivekgupta008/cooldown-phase1-s0-profile-opts` — fused AdamW / torch.compile profile (GPU, ~15 min once scheduled); queued.

## Blocked

- Maximum session runtime: measured on the first long Stage 2 segment.

## Needs human decision

- None required. Open methodology questions for reviewers are listed in `docs/UPDATES.md`.

## Quota used per account this week

`vivekgupta008` 0.00 / 30.00 GPU h, `gvivek008` 0.00 / 30.00 GPU h at 16:35 IST; refresh 2027-01-02 00:00 UTC.

## Next 48 h

- On data completion: compare Track N shard hashes across accounts, write `analysis/STAGE1.md`.
- Apply the throughput profile result, pre-register the LR-sweep rule, smoke the two-GPU pair on real data, then launch the Track N LR sweep (3 × 100M tokens).
- Acquire and convert the SmolLM2-135M pre-decay checkpoint for Track S.
