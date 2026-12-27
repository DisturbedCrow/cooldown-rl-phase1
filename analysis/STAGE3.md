# Stage 3 — Arms (Track N, nano 50M) and the G1 gate

All numbers are the **final full validation** (every token of `val_mix`, 19,979,190 tokens; `val_fwe`, 4,994,286
tokens) written by `train/pretrain.py` (`"final": true, "full": true` in each `eval.jsonl`) and, for D, by
`train/merge.py` (`merge.json`). Arms branch from the seed's stable checkpoint at 0.8B tokens and differ from it only
in the LR schedule (checked by `configs/audit_track_n.py` and refused otherwise by `pretrain.train`).

## Seed 0 (pod `seed0-a`, finished 2026-12-27 01:09 UTC)

![Seed-0 arms](fig/stage3_arms_seed0.png)

| Arm | Schedule from 0.8B | Tokens | Non-finite steps | val_mix (full) | val_fwe (full) |
| --- | --- | ---: | ---: | ---: | ---: |
| A | (none: the stable checkpoint) | 0.8B | 0 | 3.268 | 3.501 |
| **B** | linear decay 2e-3 → 0 over 0.2B | 1.0B | 0 | **3.084** | **3.303** |
| C | constant 2e-3 | 1.0B | 0 | 3.237 | 3.468 |
| D | uniform merge of C's 20 snapshots (810M … 1,000M) | 1.0B | — | 3.103 | 3.324 |

Sources: `results/stage2/n-s0-stable/eval.jsonl`, `results/stage3/n-s0-{B,C}/eval.jsonl`,
`results/stage3/n-s0-D/merge.json`.

- **Cooldown gap (B − C): −0.154 nats on val_mix (−4.8%), −0.165 on val_fwe.** B − A = −0.184.
- **Merge (H5, preliminary):** D − B = +0.019 nats, i.e. D recovers 88% of the B–C gap without any extra training.
  H5's criterion is "D within 20% of the B–C gap of B" (20% × 0.154 = 0.031): met on seed 0.
- **G1** compares the B–C gap with the seed-to-seed std of the arms, so it is **not decided on one seed**. For scale
  only: the 100M-token sweep's two seeds at 1e-3 differed by 0.9% (0.036 nats); the seed-0 gap is about 4× that.
  Seeds 1 and 2 (pods `seed1`, `seed2`) decide it.

![Seed-0 merge](fig/stage3_merge_seed0.png)

The merge figure uses the cheap periodic eval (20 fixed batches) for every C snapshot and for the running merge; that
estimator reads ~0.05 nats higher than the full validation (C's last snapshot: 3.289 on 20 batches vs 3.237 full), so
only the full-validation numbers above are compared across arms.
