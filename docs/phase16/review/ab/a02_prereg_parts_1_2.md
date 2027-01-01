# 2. Pre-registration of Parts 1 and 2, and the money rule (verbatim)

## Part 1 — what Papers A and B need before 1.7B (priority 1)

### P1.0 — SFT finals with checkpoints kept (supporting runs for P1.1 c(u) and P1.4; A100)

The exact W2 recipe (`tools/p15_sft_job.py`, R8, 300 steps, eval every 25, the same `--set` values as the original wave) at LR 3e-5 and 1e-4, with the final checkpoint pushed to the Hub:
- **re-executions** (same name with prefix `p16-sft-`, same seed and config as the original): A, B, C, D × seeds 0–2 (23 runs; `p15-w2-n-s2-A-lr1e-4` is on the Hub and is used as is) and B, C × seeds 4–5 (8 runs). Each is a same-seed re-execution replicate of its original: its step-300 pass1, Δ`val_fwe` and `update_norm` are reported beside the original's (no rule; the analyses use the **original** runs' logged numbers and the re-execution's direction u, and say so);
- **new**: D × seeds 3–5 (6 runs) and A × seeds 3–5 (6 runs), the same recipe (they add points to P1.1's predictor and give P1.4 its D directions on seeds 3–5; A on seeds 3–5 is extra).

### P1.1 — Directional-curvature predictor at θ₀ (A100, no training)

For every model of M42 (and the extras, labelled): Hutchinson trace (R10), `λ_max` (20 iterations), c(`g_SFT`) and c(`g_RL`) (R10, seeds 0/1 with the doubling rule), at θ₀, on `L32`. c(u) at θ₀ (R10 operational) for every fine-tuned run of these models whose final exists: the W2 SFT runs at 3e-5 and 1e-4 (P1.0's re-executions or the originals on the Hub), the W2x/W2y/A32 SFT finals on the Hub, every Track N RL final at RL LR 1e-5 and 3e-5 on the Hub (Phase 1 seeds 0–2, W6 seeds 3–5) and at 7e-6, 2.6e-5, 1e-4 (A32/A33; extras), the W5 k = 4 finals on the Hub, and every P1.2 final.

**Analysis** (`analysis/phase16/predictor.py`; every input read from the committed logs). Points = every Track N fine-tuned run with a measured Δ`val_fwe` and ‖Δθ‖ at its end: SFT (Δ from `eval.jsonl` step 300 − step 0 `loss_val_fwe`, ‖Δθ‖ = `update_norm` at 300; W2, W2x, W2y, P1.0's new runs — re-executions are not extra points), RL k = 1 (W1/W1b/W1c `loss.json`, ‖Δθ‖ = step-300 `update_norm`), RL k > 1 (W5, A31, P1.2; on-run `loss.json`). **The pre-registered predictor is P = ½ · c(`g_alg`) · ‖Δθ‖²** with c(`g_alg`) the run's θ₀ mean c(g) of its type (SFT runs: c(`g_SFT`); RL runs, any k: c(`g_RL`)). Comparators: `Q_tr` = ½ · (trace/d) · ‖Δθ‖² (d = number of parameters); `kl_exact` (SFT: its step-300 eval row; RL: W1's / P1.3's measurement); ‖Δθ‖². Per algorithm (SFT, RL k = 1, RL k > 1) and pooled: Spearman ρ (all points) and R² of the OLS fit log Δ`val_fwe` = a + b log X (points with Δ ≤ 0 excluded from the log fits only, counted and listed), for X ∈ {P, `Q_tr`, `kl_exact`, ‖Δθ‖²}, plus the fitted slope b and the pooled residual by algorithm. The ratio **c(g)`_B` / c(g)`_C` per seed** (SFT and RL directions) against `trace_B` / `trace_C` per seed. **c(u) vs c(g)**: per run c(u)/c(`g_alg`) and cos(u, `g_alg`); per algorithm the median and range. Figures (`analysis/phase16/figs.py`): the **central figure** = two panels with the same points, Δ`val_fwe` vs P (left) and vs `kl_exact` (right), log–log, one marker per algorithm (SFT ○, RL k = 1 △, RL k > 1 □), one colour per arm (Phase 1.5's palette, E arms on one ramp), points with Δ ≤ 0 drawn at the axis floor with an open marker.

### P1.2 — Off-policy dose with mechanism control (T4 lanes)

`updates_per_batch` k = 2 and k = 8 for A@3e-5 and B@3e-5 × seeds 0–2 (12 runs: `rl-p16-k-n-s<s>-<A|B>-lr3e-5-k<2|8>`), plus the mechanism control k = 4 with **negative advantages zeroed** for A and B × seeds 0–2 (6 runs: `...-lr3e-5-k4-negzero`, new config key `advantage_clip_min=0.0`, default `None`; advantages are replaced by max(A, `advantage_clip_min`) after the group-mean subtraction; `None` = unchanged). 300 batches, frozen config otherwise, the main tasks, the T4 lanes (A100 only as the hardware rule above allows). R11 at the end of each run. The existing k = 1 (Phase 1 `rl-n-s<s>-<A|B>-lr3e-5`) and k = 4 (W5 `rl-p15-w5-n-s<s>-A-lr3e-5-k4`, A31 `rl-p15-w5-n-s<s>-B-lr3e-5-k4`) complete the dose. **Every final → the Hub** (each run's `segment.json` and its step-300 folder pushed by the lane; the queue checks the Hub before marking it done). Every final: `L512` losses (on-run `loss.json`, W5's `post_measure`) + `L32` `val_fwe`, `kl_exact`, ‖Δθ‖, last-50-step entropy, pass@1/8/64 (`tools/p16_final_measure.py`, the same tools as W1). **Analysis** (`analysis/phase16/offpolicy.py`): Δ`val_fwe`, ‖Δθ‖ and `kl_exact` vs k ∈ {1, 2, 4, 8} per arm with per-seed lines; forgetting at matched ‖Δθ‖ between each k-run and the SFT runs of the same arm and seed (the lowest-LR SFT run of that arm and seed whose step-300 `update_norm` ≥ the k-run's ‖Δθ‖, read on its 25-step grid with `robust.interp_at`; none → "beyond the SFT range", listed); the negative-zeroed k = 4 against plain k = 4 per arm and seed: ratio of Δ`val_fwe`, ratio of ‖Δθ‖, ratio of Δ`val_fwe`/‖Δθ‖². **Mechanism prediction** (reported, no gate): "holds" for an arm iff Δ`val_fwe`/‖Δθ‖² of negzero ÷ that of plain k = 4 is < 0.5 on all 3 seeds. **Sign test "B's rise with k exceeds A's"**: `rise_X`(k) = Δ`val_fwe`(X, k) − Δ`val_fwe`(X, 1), d = `rise_B` − `rise_A` for each (seed, k ∈ {2, 4, 8}): one-sided sign test over the 9 pairs and per k over 3 seeds; beside it, per seed, the difference of the OLS slopes of log Δ`val_fwe` on log₂ k (B − A).

### P1.3 — `kl_exact` and forgetting on every existing k = 4 final (A100)

For each W5/A31 k = 4 final on the Hub (7: A@3e-5 × seeds 0–2, B@1e-5 × seeds 0–2, B@3e-5 seed 2): `kl_exact` (256 eval prompts, W1's tool) and Δ`val_fwe` on `L512` and `L32` against θ₀. Table: k = 1 vs k = 4 for the same arm/seed/LR, `kl_exact`, Δ`val_fwe`, ‖Δθ‖ side by side (k = 1 from W1).

### P1.4 — Probe with SFT directions and the D arm (A100)

`tools/p16_probe.py`, loss only. Per seed s: bases X = θ₀ of B, C, D (seeds 0–5) and A (seeds 0–2); directions `d_Y`^T = `θ_final` − θ₀ of arm Y's run of type T ∈ {SFT 3e-5, SFT 1e-4, RL 3e-5} (SFT: P1.0 / the Hub originals; RL: Phase 1 seeds 0–2, W6 seeds 3–5; Y ∈ {B, C, D}, plus A on seeds 0–2). For every ordered pair (X, Y) of the seed's arms (B, C, D; A added on seeds 0–2) and t ∈ {1, 2}: ΔL(X + t·`d_Y`^T) = L(`θ₀_X` + t·`d_Y`^T) − L(`θ₀_X`) on `L512` `val_fwe`. The diagonal X = Y is the own direction. **Random control**: for each seed and type T, 8 Gaussian directions `r_i` (CPU generator seeded 4242 + 100·s + i, i = 0..7, the same draws for every base), each scaled to `n_T` = the mean ‖`d_Y`^T‖ over the seed's arms; ΔL(X + t·`r_i`) for every base X and t ∈ {1, 2}; reported as the mean over the 8 draws and their sd. **Analysis** (`analysis/phase16/probe16.py`): for every shared direction d = `d_Y`^T and t, the ratios ΔL(B + t·d)/ΔL(C + t·d), ΔL(B + t·d)/ΔL(D + t·d), ΔL(D + t·d)/ΔL(C + t·d), and the same for the random mean; per-seed one-sided sign tests (B > C, B > D) and a two-sided sign test for D vs C, per (T, t, Y) and pooled over Y. **Prediction** (reported, no gate): ΔL(B + t·d) > ΔL(C + t·d) ≈ ΔL(D + t·d) for every shared d. Reading per (T, t): "holds" iff B > C and B > D on every seed for every Y, and D − C is positive on ≤ 4 of 6 seeds and negative on ≤ 4 of 6 seeds for every Y (no consistent sign).

### P1.5 — 4-bit quantisation robustness (A100)

R13 on A, B, C, D × seeds 0–5 (24), B′, F, E05, E10, E25, E50 × seeds 0–2 (18), Track S `A_S`, `B_S`, `C_S`, `D_S` (4); extras E05–E50 × seeds 3–5 (12, labelled). Report Δ`val_fwe` and Δ pass@1 per arm (mean ± sd), Spearman of Δ`val_fwe` (and of Δ pass@1) against the P1.1 trace across all Track N models (M42 + extras, seeds as points), and the paired B − C, B − D, C − D per seed (paired one-sided/two-sided t and sign test, n = 6). Prediction (Paper B, reported, no gate): D ≈ C < B in quantisation loss.

### P1.6 — Refresh the Phase 1.5 figures that Paper A reuses

`analysis/phase16/figs.py`: dose–response (forgetting per move, Δ`val_fwe`/‖Δθ‖², vs the P1.1 trace; 10 arms × 6 seeds where seeds 3–5 exist, else 3; SFT 1e-4 and RL 3e-5 panels); matched-move B/C/D/A under SFT and RL (robust.py's numbers, with D and A added where their runs exist); the probe (P1.4); same colours and markers as P1.1's central figure. `docs/PHASE16.md` §A holds every number these figures show (generated, never typed).

**Part 1 is green** when P1.1–P1.6 are reported with their numbers in `docs/PHASE16.md` and STATUS, and every new final is on the Hub.

## Part 2 — 1.7B readiness report (A100). No matrix runs.

- **P2.1** as the prompt: the Hub record of `HuggingFaceTB/SmolLM2-nanotron-ckpt` `1700M/pre-decay` and `360M/pre-decay` (revision sha, step, `config.yaml` batch = `micro_batch_size × batch_accumulation_per_replica × dp × sequence_length`, peak LR, schedule); conversion with `tracks_s/convert_nanotron.py` (the Track S path); verification: `val_fwe` loss of the converted model against the released model's loss on the same shards within 0.02 nats — the "released model" = `HuggingFaceTB/SmolLM2-1.7B-intermediate-checkpoints` (or `-360M-`) at the same step if that repo has it, else the nanotron model's own loss computed in fp32 from the unconverted bf16 tensors by an independent re-implementation of the forward (stated which); plus 20 greedy generations of fixed prompts read for sanity (text in the report).
- **P2.2** smokes (R12) at 360M then 1.7B: 10-step GRPO (Track-S-style frozen config, 64 placeholder GSM8K-style problems with the `Final answer:` marker), 10-step SFT, a 16-probe Hutchinson trace, one directional HVP, one `val_fwe` measurement, lm-eval MMLU (100) + HellaSwag (200) + ARC-easy (200). Recorded: peak memory, s/step GRPO (gen/train), s/step SFT, s per HVP, s per eval, `sync_err`.
- **P2.3** cost sheet from the measured rates (the prompt's matrix at 1.7B and 360M, one A100 and two GPUs), in STATUS under "Needs human decision: second GPU for the 1.7B matrix?", and stop there.

## Money (R9; Azure retail Spot 2026-12-29: T4 $0.164–0.179/h, A100 80 GB $0.970/h)

Estimates (measured Phase 1.5 rates; written to STATUS before each part):

| item | runs | rate | estimate |
| --- | --- | --- | --- |
| P1.0 SFT | 43 × 300 steps | A100 slot ≈ 0.2 h each, 5 in parallel | ≈ 2 A100-h ≈ $2 |
| P1.1 θ₀ curvature | 58 models × (64 probes + 20 power + ~6) HVPs on `L32` | ≈ 3.5 s/HVP (4090 Stage 3: 14 s per 131k tokens) | ≈ 6 A100-h ≈ $6 |
| P1.1 c(u) | ≈ 150 finals | download + 1 HVP | ≈ 1 A100-h ≈ $1 |
| P1.2 | 18 T4 runs (k = 2: 1.4 h, k = 8: 3.8 h, negzero: 2.3 h) + 18 measurements | W5 k = 4: 6 s gen + 4.5 s per update | ≈ 45 T4-h + 1 A100-h ≈ $9 |
| P1.2b (if R11 adds k = 16) | ≤ 6 × 6.5 T4-h | | ≤ $7 |
| P1.3 + P1.4 + P1.5 | 7 + ≈ 1,800 loss evals + 58 × 2 quantised evals | | ≈ 4 A100-h ≈ $4 |
| Part 2 | conversions + smokes | | ≈ 5 A100-h ≈ $5 |
| Part 3 | 3 + 9 + 6 runs × 1,500 steps (P3.0) | T4 k = 1 ≈ 15 s/step; X1 ≈ 26 s/step | ≈ 160 T4-h ≈ $28 (less on Kaggle from Jan 2) |
| **Total** | | | **≈ $55–62** — at the cap; Part 3 on Azure is started only if spent + Part 3's remaining estimate ≤ $60, else its rest waits for Kaggle and the human is asked |
