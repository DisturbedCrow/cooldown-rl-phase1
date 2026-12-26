# Phase 1 status

Updated: 2026-12-26 17:45 (Asia/Kolkata). Narrative version with figures: [docs/UPDATES.md](docs/UPDATES.md).

## Done since last update

- Stage 1 done (`analysis/STAGE1.md`): Track N 1.225B tokens (16 shards), Track S 620M (12 shards), 0 leaked test questions, the two Track N builds are byte-identical across accounts. Risk logged: FineMath uses `####` (our answer marker) as a heading.
- All 19 finished Kaggle notebooks made public (save without run; outputs and kernel inputs unaffected, tested).
- Notion update page moved to the user's own workspace (link in `docs/UPDATES.md`), editable by link.
- LR-sweep selection rule pre-registered: `configs/stage2/LR_SWEEP_PREREG.md`.

## Running now (kernel ids, account, ETA)

- `gvivek008/cooldown-phase1-s2-sweep-smoke` — 10-step GPU smoke of the sweep spec on real data; queued for a T4 x2.
- `vivekgupta008/cooldown-phase1-s0-profile-opts` — fused AdamW / torch.compile profile; queued for a T4 x2 since ~16:00 IST.

## Blocked

- Kaggle T4 x2 queue: both GPU kernels queued (profile for ~1.75 h). Nothing else is blocked.

## Needs human decision

- None required. Reviewer questions 1-6 are in the Notion page / `docs/UPDATES.md`; question 6 (exploratory SmolLM2 pre- vs post-cooldown RL) is waiting on the human.

## Quota used per account this week

`vivekgupta008` 0.00 / 30.00 GPU h, `gvivek008` 0.00 / 30.00 GPU h; refresh 2027-01-02 00:00 UTC.

## Next 48 h

- Smoke green -> launch the LR sweep (lr_sweep_a on gvivek008, lr_sweep_b on vivekgupta008), ~2 h each session.
- Apply the LR rule, write the pick into STAGE2.md, launch 3 seeds x 0.8B tokens of stable training (segmented, ~14 h each).
- Acquire and convert the SmolLM2-135M pre-decay checkpoint for Track S.
