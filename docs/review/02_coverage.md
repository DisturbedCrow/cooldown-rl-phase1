## 2. What was done, against the spec

### 2.1 Done

| Spec item | Done | Where |
| --- | --- | --- |
| Stage 0: harness, smoke, throughput, resume chain, vLLM on T4 | yes | `STAGE0_REPORT.md`, `analysis/STAGE0B_RUNPOD.md` |
| Stage 1: data, leak check, samples, tokenizer stats | yes (0 leaks; byte-identical rebuild) | § 4, `analysis/STAGE1.md` |
| Stage 2: LR sweep (pre-registered rule), 3 stable runs, curves, throughput, fp16 overflow count | yes (0 non-finite steps in every Track N run) | § 5 |
| Track S stable checkpoint (pre-decay, converted, verified) + re-warm | yes | § 7 |
| Stage 3: all 10 arms × 3 seeds; val loss on both val sets; G1 | yes; G1 passed | § 5 |
| Sharpness (Hutchinson trace, λ_max) on the pretraining loss, every arm | yes, 30 models | § 5, § 6D |
| Solution density (σ ∈ {1e-3, 3e-3, 1e-2}, 20 draws, both conditions) | yes, but saturated (1.0 everywhere); wider σ added by amendment | § 5 |
| Output entropy and ECE | yes, 30 models | § 6D |
| Pre-RL pass@k up to k = 64, every arm | yes (Colab, 30 models, 256 test problems × 64 samples per cell) | § 6E |
| Geometry: ‖θ_B − θ_A‖, ‖θ_B − θ_C‖, interpolation A→B, C→B (11 points) | yes, 3 seeds; no barrier | § 5 |
| Weight spectra A vs B | measured for all 30 models (summaries) | § 6D |
| Calibration, frozen task config | yes (seed-0 A) | § 5, § 6 |
| RL-LR sweep {3e-6, 1e-5, 3e-5} on A, B, 3 seeds, pre-registered pick | yes | § 6 |
| GRPO on every arm at both picks, 3 seeds | yes (48 runs) | § 6 |
| KL = 1e-3 robustness on A and B | yes (6 runs) | § 6 |
| H2, H3, H5, H6 | yes | § 6 |
| H4 (repetition / max length before vs after RL) | yes, in this dossier (it had not been read before) | § 6A |
| Reward, entropy, KL, length, repetition curves per arm | yes, in this dossier (means over seeds; the spec asked for ± sd bands) | § 6B |
| RL-LR sweep table showing the gap is not an LR artefact | yes | § 6 |
| Extension X1 (matched headroom) | yes (9 runs) | § 6 |
| Track S RL: A_S, B_S at both Track N picks | yes (+ exploratory Cx, Dx) | § 7 |

### 2.2 Not done (required by the spec)

| Spec item | Status | What it would answer |
| --- | --- | --- |
| **Stage 5: SFT arms (A/B/C/D × SFT LR {1e-5, 3e-5, 1e-4}), H1, SFT → GRPO on A and B** | not started | Whether the published SFT finding (cooldown hurts SFT) replicates at this scale. The spec says the RL result must be read against it ("if it does not replicate, say so loudly") |
| Stage 6: RESULTS.md, `paper/` skeleton, related-work notes, NEXT_PHASE.md | not started | The write-up and the costed next phase |
| **Update geometry:** ΔW = W_after − W_before per matrix; share of ‖ΔW‖_F in the top-1% singular directions of W_before | not done | Whether cooldown changes *where* RL moves the weights ("RLVR learns off the principals") |
| **Forgetting:** pretraining val loss after RL, per arm | not done | RL's Razor comparison; whether B's lower loss survives RL |
| pass@64 after RL on the same 512 problems (the analysis additions) | not done (pass@8 and greedy are logged) | Expansion vs sharpening of the distribution |
| Sharpness on the RL-task loss (spec: "also on the RL-task loss") | not done (val_mix only) | Flatness where RL acts |
| Time-to-entropy-collapse per arm | not done (no threshold defined; entropy is reported at 3 windows) | Exploration budget during RL |
| Track S: LR sweep on A_S, B_S; C_S and D_S RL | not done: Track S used Track N's two picks, and C_S was unstable | A Track S-specific LR effect |
| "What would change my mind" line in every analysis file | only in some files | — |
| Optional: RL-then-anneal | not run | The constructive recipe |

### 2.3 Deviations from the spec (all dated in the files named)

- **Hardware.** Track N pretraining ran on rented RTX 4090s (Runpod), not Kaggle T4s, after the Stage 0b benchmark (human decision). RL ran on T4s (Kaggle, Colab, Azure Spot). Track S's C re-run, RL and measurements ran on an Azure Spot A100 (amendment 2026-12-28 01:52).
- **LR sweep:** warmup 1M → 8M tokens and an added "no upward drift" clause 4 (amendments, before any sweep run).
- **Solution density:** the task condition was implemented late, and wider σ ∈ {0.03, 0.1, 0.3} were added (amendment D1, after seeing the saturation).
- **Track S answer marker:** `Final answer:` instead of `####` (D4).
- **Track S** is one seed (the spec allows 1); its RL tasks are add 3 + sub 2 + sort 7 (calibrated on A_S).
- **The exploratory off-the-shelf SmolLM2 RL was dropped** (D3): no task cell was in the calibration band.
- **C_S was re-run once** on a different GPU (human decision) after attempt 1 diverged. Both attempts are reported.
