# Track N on Runpod — launch plan

**Status 2026-12-27:** launch 1 approved by the human (launch-1 prompt §1.1), gated on `runpod/PREFLIGHT.md`.
Pod 2 (seed 1: stable → B, C → D, ≈ $1.85) is approved for this round and starts only when seed-0 stable has passed
0.4B tokens with non-finite < 0.5%, no clause-2 spike, no clause-4 drift so far and ≥ 150k tok/s on real data.
Checkpoint repo: `vivek008g/cooldown-rl-phase1-ckpts` (private; the Hugging Face account is vivek008g).

Hardware and config are fixed by `analysis/STAGE0B_RUNPOD.md`: **one RTX 4090 per pod**, on-demand $0.89/h,
image `runpod/pytorch:3.1.1-cu1300-torch280-ubuntu2404` (PyTorch 2.8 template, CUDA 13.1.1), every run at micro-batch 32 ×
accumulation 4 (131,072 tokens/step), fused AdamW + `torch.compile`, fp16 autocast + GradScaler.

## Pod spec (every pod)

| Item | Value |
| --- | --- |
| GPU | 1 × RTX 4090 (24 GB), On-Demand |
| Template | PyTorch 2.8.0, version CUDA 13.1.1 · Ubuntu 24.04 · 3.1.1-2.8.0 |
| Container disk | 30 GB (data 2.45 GB + up to ~14 GB of checkpoints and C's 20 snapshots + pip), no network volume |
| Environment | `CODE_SHA`, `POD_PLAN` (`launch1` or `seed`), `POD_TAG`, `SEED`, `PEAK_LR`, `HUB_REPO=vivek008g/cooldown-rl-phase1-ckpts`; `HF_TOKEN` and `KAGGLE_API_TOKEN` as Runpod **secrets** |
| Command | Web Terminal: `nohup bash -c "curl -sL https://raw.githubusercontent.com/DisturbedCrow/cooldown-rl-phase1/$CODE_SHA/runpod/track_n.sh \| bash" > /workspace/track_n.out 2>&1 &` (see `runpod/README.md`) |
| Fail-fast | seven pod start checks (`train/pod_checks.py`) before any training; the pod terminates itself when the chain ends |

Tokens are never typed by the agent: the human adds two Runpod secrets once (Settings → Secrets: `hf_token`,
`kaggle_api_token`) and the pod environment references them as `{{ RUNPOD_SECRET_hf_token }}` and
`{{ RUNPOD_SECRET_kaggle_api_token }}`.

## Launch order (seed-0-first, pre-registered in docs/UPDATES.md)

| # | Pod | Jobs (sequential on one GPU) | Tokens | Est. GPU-h | Est. cost | Depends on |
| --- | --- | --- | ---: | ---: | ---: | --- |
| **1** | **seed0-a** | LR sweep (1e-3 s0, 2e-3 s0, 4e-3 s0, 1e-3 s1) → apply `LR_SWEEP_PREREG.md` → seed-0 stable (resumes its sweep run, +0.7B) → seed-0 arms **B** and **C** (+20 snapshots for D) | 1.5B | 2.8 | **$2.50** | — |
| 2 | seed1, seed2 (parallel) | stable (0.8B) → arms B, C | 2 × 1.2B | 2 × 2.1 | $3.70 | LR from pod 1; GRPO on seed 0 started |
| 3 | seed0-b, seed1-b, seed2-b | arms B′, F, E05, E10, E25, E50 | 3 × 1.2B | 3 × 2.1 | $5.60 | GRPO on seed 0 A/B/C done |
| — | Track S (separate plan) | SmolLM2-135M branches B, C (needs the pre-decay checkpoint converted first) | 1.0B | 3.6 | $3.20 | its own approval |

GPU-hours include setup (~15 min per pod: clone, pip, 2.45 GB data download and hash check), one 60–90 s compile warm-up
per job, and the full-validation pass at the end of each job (25M tokens, ~1 min).

**Only launch 1 is asked for now.** Launches 2 and 3 come back for approval with real numbers from launch 1.

## Cost against the $50 cap

| Item | Estimate | With 25% contingency |
| --- | ---: | ---: |
| Spent so far (RTX 4090 benchmark) | $0.41 | $0.41 |
| Launch 1 (this approval) | $2.50 | $3.13 |
| Launches 2–3 (later approvals) | $9.30 | $11.63 |
| Track S (later approval) | $3.20 | $4.00 |
| **Total Phase 1 plan** | **$15.41** | **$19.17** |
| Left in the $50 cap (reserve for reruns, or GRPO if Kaggle is too slow) | | **$30.83** |

Before every new pod is created, the Runpod balance is read and the running spend in `STATUS.md` is updated; no pod is
created if the spend so far plus that pod's estimate would pass $50.

## Running and monitoring launch 1

1. Set `CODE_SHA` to the commit that is current when the go is given, `PHASE=sweep`, and start the pod.
2. When the sweep ends (~45 min), `train/runpod_chain.py` has pushed the four runs (`eval.jsonl`, `train_log.csv`,
   `segment.json`, `ckpt.pt`) to the checkpoint repo. I apply the pre-registered rule mechanically to those files and
   write the pick and the four curves to `analysis/STAGE2.md`.
3. On the same pod: `PHASE=stable SEED=0 PEAK_LR=<pick>`, then `PHASE=arms SEED=0 PEAK_LR=<pick>` with
   `--only n-s0-B n-s0-C` (B′/F/E wait for launch 3).
4. Progress is checked every 15 minutes from `segment.json` / `eval.jsonl` in the repo (and the pod's web terminal).
5. When the last job has pushed, the pod is **terminated** (not stopped) and the spend recorded.

## Failure handling

- **Pod dies or is preempted:** start a new pod with the same spec and rerun `track_n.sh`. Each job resumes from its last
  checkpoint pushed to the repo (pushes every 15 minutes), so at most ~15 minutes of training are lost.
- **A job fails** (non-zero exit): the chain stops; nothing later starts. The log goes to `STATUS.md` → Blocked.
- **Throughput below 150k tok/s** on real data in the first job: the pod is stopped and the plan comes back before
  more is spent (see "What would change my mind" in `analysis/STAGE0B_RUNPOD.md`).
- **Spend check:** before every pod creation; a pod is terminated as soon as its chain ends.

## Questions for the human

1. **Approve launch 1? (y/n)** — one RTX 4090 pod, ~2.8 h, ≈ $2.50 ($3.13 with contingency).
2. **Checkpoint repo:** the Hugging Face repo name (e.g. `<your-hf-username>/cooldown-rl-phase1-ckpts`), and keep it
   private until the write-up (recommended)?
3. **Secrets:** please add `hf_token` (a write token for that repo) and `kaggle_api_token` as Runpod secrets; I will
   reference them, never type them.
4. **A100 benchmark:** skip it (recommended; it cannot change the decision rule's outcome), or run it for ≈ $0.90?
5. **Answer marker:** see `STATUS.md` → Needs human decision (keep `####` with the verifier fix, or switch).
