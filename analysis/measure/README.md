# `analysis/measure/`: pre-RL measurements of each arm (Lane D.1)

These are the flatness, sharpness, calibration and geometry numbers that hypothesis H3 needs
(`EXPERIMENT_SPEC.md` §7) and that §8 "After Stage 3" lists. Each module's docstring holds the exact
definition and the JSON keys it writes. This page summarises them.

No number in this folder is a result yet. The CPU tests (`tests/test_measure.py`) run on the `tiny`
shape and on toy problems with known answers. They test the code and nothing else.

## Definitions

All losses are the token-weighted mean next-token cross-entropy, in nats, over the target positions of a
fixed loss set. The model is in fp32 with no autocast and uses PyTorch's math SDPA backend, the only one
with a double backward (`common.py`). There are two loss sets, and every arm is measured on the same
tokens (`loss_sets.*.tokens_sha256` in the JSON):

- **`val_mix`** (the pretraining loss): 8 batches × 16 rows × 1024 tokens from the `val_mix` shards. Batch
  `k` is `TokenStream(val_mix, 49152, 1024, seed=4242).batch(k, 16)`. That is 131,072 input tokens and
  130,944 targets.
- **`tasks`** (the RL-task loss): the first 512 examples of `tasks.gen.stream(0, "test")`, encoded as in
  pretraining (text tokens + EOS, no BOS). Only the solution tokens are targets: everything after
  `Q: …\nA:`, including the final EOS.

| Measure | Exact definition |
| --- | --- |
| Hessian trace (`curvature.py`) | Hutchinson: `mean_i v_iᵀ H v_i` over 20 Rademacher probes (CPU generator, seed 0, so every arm gets the same probes). `H` is the Hessian of the fixed-set loss with respect to all parameters, with the tied embedding counted once. Each `Hv` is exact, by double backprop in fp32, accumulated over micro-batches. The JSON also reports std, stderr and the per-tensor block traces. |
| Top eigenvalue (`curvature.py`) | Power iteration on exact HVPs: `v_0 ~ N(0, I)` (seed 0), 20 iterations. The estimate is the last Rayleigh quotient `vᵀHv` with `‖v‖ = 1`. This is the eigenvalue of largest magnitude, with its sign kept. The relative change over the last iteration and `‖Hv − λv‖/|λ|` are reported as convergence diagnostics. |
| Solution density (`density.py`) | Draws 20 directions `d_k`: Gaussian, then filter-normalised (Li et al. 2018). Each row of every 2-D weight is scaled to the norm of the same row of θ, and each 1-D gain vector is scaled to its own norm. Every weight is perturbed. Draw `k` is the same for every σ and every arm. For each σ ∈ {1e-3, 3e-3, 1e-2}, `Δ_k = L(θ + σ d_k) − L(θ)`. Density is the fraction of draws with `Δ_k ≤ ln(10/9) = 0.105` nats, i.e. the draw keeps at least 90% of `exp(−L)`. The JSON also reports the mean, std, median, min and max of Δ. |
| Entropy and ECE (`calibration.py`) | The first 2,000 test-split task examples are teacher-forced on their reference solutions, and only the solution tokens (including EOS) are scored, pooled over all examples. Entropy is the mean of `−Σ p ln p` (in nats). ECE is top-1: `Σ_m (|B_m|/n) |acc − conf|` over 15 equal-width bins `((m−1)/15, m/15]`. The JSON also reports accuracy, NLL, the reliability bins, p(EOS) at the stop position, and every quantity by task kind. |
| Interpolation (`interpolation.py`) | The loss of `(1−α)θ_X + αθ_B` at α ∈ {0, 0.1, …, 1}, for X ∈ {A, C}, on the same fixed loss sets. The JSON also reports the barrier `max_α [L(α) − ((1−α)L(0) + αL(1))]`, the minimum and its α, and `‖θ_B − θ_X‖₂` (absolute, and relative to `‖θ_X‖`). |
| Spectra (`spectra.py`) | Float64 `svdvals` of every 2-D weight: all linears, plus the embedding (which is also the tied head). For each matrix: σ₁, `‖W‖_F`, stable rank `Σσ²/σ₁²`, effective rank `exp(H(σ/Σσ))` (Roy & Vetterli 2007), the energy share of the top `⌈r/100⌉` values, and all singular values. |

The definitions above depart from brief §8 in two places:
- **Solution density uses the loss criterion only.** Aleph Alpha's pass@1 retention criterion needs
  sampled generations for every perturbed model. This module does not compute it. The teacher-forced
  `tasks` loss set is its deterministic stand-in.
- **The entropy here is teacher-forced.** The RL loop's step-0 rollout entropy is the on-policy
  counterpart.

## Running

```bash
python -m analysis.measure.run --models A=<path> B=<path> C=<path> D=<path> \
    --eval_dir <val_mix dir or glob> --out <json> \
    [--measures trace eig density entropy interp spectra] [--loss_sets val_mix tasks] [--smoke]
```

`--models` accepts any path that `train/load.py` reads, or `hf://<org>/<repo>[@rev]/<path>`. A path that
ends in `/` is a folder, fetched with `snapshot_download`. Run with `--help` for every size and seed flag.

The output JSON is rewritten after every measure. Its top-level keys are:
- `schema`, `meta`, `settings`, `models`, `loss_sets`, `entropy_set`;
- `hessian_trace[arm][set]`, `top_eigenvalue[arm][set]`, `density[arm][set]`;
- `entropy_ece[arm]`, `interpolation["X->B"]`, `spectra[arm]`.

To run the tests (tiny shape, CPU, about 1 minute in total):

```bash
python -m unittest tests.test_measure -v
```

### Kaggle, seed 0

The runner's docstring (`run.py`) holds the two exact `kaggle_harness/push_job.py` commands:
- a `--smoke` kernel first, then the real job;
- both on account `first`, with kernel source `vivekgupta008/cooldown-phase1-s1-data-n`;
- `--eval_dir '/kaggle/input/**/data/N/val_mix'`;
- models `hf://vivek008g/cooldown-rl-phase1-ckpts/runs/n-s0-{stable,B,C}/ckpt.pt` and `…/runs/n-s0-D/`.

**Needs a human step:** the checkpoint repo is private, so the kernel needs a Kaggle secret named
`HF_TOKEN` attached in the kernel editor. Without it, the downloads fail before any measurement starts.
I have not checked whether the secret survives a later API push of the same kernel.

## GPU time on one T4 for the 50M model: **estimate, not measured**

**Assumptions:**
- `nano_50m` has 81.0M parameters (49.6M non-embedding + 31.5M tied embedding).
- A forward pass costs 188 MFLOP per token: `2 × 81.0M` for the matmuls plus `4·L·T·d` for full T×T math
  attention.
- The T4 sustains **4 TFLOPS in fp32** (half its 8.1 TFLOPS peak). Every measure runs in fp32.
- One HVP by double backprop costs **5 forward passes**.
- The task sequences average ≤ 118 tokens (taken as ≤ 1 token per character; the true mean length in
  characters is 118). They are length-sorted, so padding is negligible.

On these assumptions, one `val_mix` loss evaluation (24.7 TFLOP) takes **6.2 s** and one HVP takes **31 s**.
The `tasks` set costs 0.40× as much.

The real numbers will come from the `seconds` field of every measure in the smoke JSON, scaled by size.

| Measure (per arm unless noted) | Work | `val_mix` | `tasks` | Total |
| --- | --- | ---: | ---: | ---: |
| Hessian trace | 20 HVPs | 10.3 min | 4.1 min | 14.4 min |
| Top eigenvalue | 20 HVPs | 10.3 min | 4.1 min | 14.4 min |
| Solution density | 1 + 3 σ × 20 draws = 61 losses | 6.3 min | 2.5 min | 8.8 min |
| Entropy and ECE | one forward over 2,000 examples (≤ 236k tokens, 38 TFLOP) | | | < 1 min |
| Spectra | 71 float64 SVDs on the CPU, the largest 49152 × 640 | | | < 1 min |
| Base losses | 1 loss per set | 0.1 min | 0.04 min | 0.15 min |
| **Per arm** | | | | **≈ 40 min** |
| Interpolation (whole run) | 2 pairs × 11 points | 2.3 min | 0.9 min | 3.2 min |
| Downloads and loading (whole run) | ≈ 3.5 GB of `ckpt.pt`, which include optimizer state | | | ≈ 5 min |
| **Seed-0 run, 4 arms, defaults** | | | | **≈ 2.8 h** (≈ 1.9 h with `--loss_sets val_mix`) |

- **The run fits one 12-hour session.** It runs on a single T4. To use both T4s, run two processes on
  disjoint arms (`--measures trace eig density entropy spectra`), then a third for `interp`, which needs
  both endpoints of a pair in one process.
- **Memory is an estimate too.** One HVP piece of 4 rows × 1024 tokens should peak at about 6–10 GB
  (logits, math-attention probabilities and the double-backward graph). The smoke run uses pieces of the
  same size and records `meta.peak_mem_gb`. If it is over about 14 GB, rerun with `--micro_batch 2`.
  This changes no number, only memory.
