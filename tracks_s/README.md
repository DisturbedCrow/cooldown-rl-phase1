# Track S starting checkpoint (SmolLM2-135M, pre-decay)

Track S continues SmolLM2-135M from the checkpoint taken just before its LR decay, then
branches into the cooldown and constant arms (`EXPERIMENT_SPEC.md` §4.1, §5). This folder
converts that checkpoint into the two forms the repo uses and checks the conversion.

- `convert_nanotron.py` converts a nanotron checkpoint folder into an HF model directory and a
  `ckpt.pt` that `train.pretrain.train` resumes or branches from.
- `convert_job.py` is the Kaggle CPU job. It downloads the checkpoint, converts it and runs the
  checks below. Its docstring holds the exact `push_job.py` commands.
- `tests/test_tracks_s.py` runs CPU tests on a tiny synthetic checkpoint in the layout below.

**Status: the kernel has not been run.** Nothing about the real checkpoint's converted weights,
logits or losses is known yet. The layout facts below come from the Hub API, and the sections
mark which parts are verified and which are assumed. No number from the synthetic tests is a
result.

## 1. What `HuggingFaceTB/SmolLM2-nanotron-ckpt` `135M/pre-decay` holds

Read on 2026-12-27 at repo revision `1d4b5389c70476e372ebe3666a3040cdc20bbeb0`. The method used no
weight downloads:
- `list_repo_tree`;
- `hf_hub_download` of the five small files;
- HTTP `Range` requests for the optimizer file's zip directory, its 100,150-byte `data.pkl`
  (parsed with a stub unpickler that executes nothing) and a few tensor values.

The folder holds 563 files and 1,883,549,650 bytes.

| Path | Size | What it is |
|---|---|---|
| `checkpoint_metadata.json` | 332 B | nanotron checkpoint version 1.4, `tp: 1`, `dp: 64`, `last_train_step: 1600000`, `consumed_train_samples: 819200000`, one data stage `"stable"` starting at step 1 |
| `config.yaml` | 2.3 KB | The full nanotron run config (see below) |
| `model_config.json` | 492 B | Llama architecture: hidden 576, intermediate 1536, 30 layers, 9 heads, 3 KV heads (head dim 64), vocab 49,152, `rms_norm_eps 1e-5`, `rope_theta 10000`, `rope_interleaved false`, `max_position_embeddings 2048`, tied embeddings, bos = eos = 0 |
| `model/model/**/model_weight*.safetensors` | 182 files, 269 MB | One bf16 file per parameter. The tensor key is `"data"`. Metadata: `unsharded_shape` and `local_global_slices_pairs` (see below). Norm files are named `model_weight.safetensors`; the others are `model_weight_pp-rank-0-of-1_tp-rank-0-of-1.safetensors` |
| `optimizer/optimizer_config.json` | 154 B | `{"type": "OptimizerFromGradientAccumulator", parallelism tp 1 / dp 64 / pp 1 / ep 1}` |
| `optimizer/optimizer_pp-0-of-1_tp-0-of-1_exp-0-of-1.pt` | 1,614,403,187 B | AdamW state plus fp32 master weights, as a torch zip with 547 storages (layout below). It loads with `torch.load(weights_only=True)`: its only globals are `_rebuild_tensor_v2`, `FloatStorage` and `OrderedDict` |
| `lr_scheduler/lr_scheduler.pt` | 4,852 B | `LambdaLR` state: `last_epoch 1600000`, `_step_count 1600001`, `base_lrs` and `_last_lr` = 0.003 for all 182 groups |
| `random/tp-0-of-1_dp-{0..63}-of-64_pp-0-of-1.pt` | 64 × 1,084 B | nanotron `RandomStates` per DP rank. They need nanotron to unpickle and are not used, because Track S uses its own seeded data stream |

**The run (`config.yaml`).**
- Seed 8, bf16, `zero_stage: 0`.
- Batch: dp 64 × micro-batch 8 × accumulation 1 × sequence 2048 = **1,048,576 tokens per step**.
- `train_steps: 2000000`.
- LR: peak **0.003**, linear warmup over 2,000 steps, then linear decay from step **1,600,000**
  over 400,000 steps to 0.
- AdamW: β = (0.9, 0.95), eps 1e-8, weight decay 0.01, fused; `clip_grad: 1.0`.
- Tokenizer `HuggingFaceTB/cosmo2-tokenizer`. Its `tokenizer.json`, `vocab.json` and `merges.txt`
  have the same git blob ids as the files in the pinned `HuggingFaceTB/SmolLM2-135M` that our
  data uses, so the tokenizers are identical.
- Dataset `datasets/smollm2-corpus`.

**Where the checkpoint is.**
- Step 1,600,000.
- 819,200,000 samples × 2048 = **1,677,721,600,000 tokens** (1.68T).
- The LR at that step is **0.003**, the peak. `_last_lr` is the LR for the next step, and the
  linear decay factor is still 1 at step 1,600,000. So this is the last step of the stable phase.

**Weights.**
- Fused QKV: `attn.qkv_proj.weight` is (960, 576), Q rows 0:576, K rows 576:768, V rows 768:960.
  The metadata `local_global_slices_pairs` records these three chunks.
- Fused gate/up: `mlp.gate_up_proj.weight` is (3072, 576), gate rows 0:1536, up rows 1536:3072.
- No tensor-parallel or pipeline shards (tp = pp = 1).
- dtype bf16.

**Optimizer file (`data.pkl`).**
- `state`: 182 entries keyed 0..181. Each entry is `{step, exp_avg, exp_avg_sq}`, fp32 and shaped
  like its parameter.
- `step`: 1,600,000.0, read from 3 of the 182 step tensors.
- `param_groups`: 182 groups, one per parameter, all with the same settings:
  - `lr 0.003`, `initial_lr 0.003`;
  - `weight_decay 0.01`, also on the norm weights;
  - `betas (0.9, 0.95)`, `eps 1e-8`;
  - `fused True`, `amsgrad False`.
- `names`: index → nanotron name, in the order embedding, then per layer `input_layernorm`,
  `qkv_proj`, `o_proj`, `post_attention_layernorm`, `gate_up_proj`, `down_proj`, then
  `final_layer_norm`.
- `gradient_accumulator`: name → fp32 tensor. All 182 tensors are views of **one contiguous fp32
  storage of 134,515,008 elements**, which is the model's parameter count. These are the **fp32
  master weights**:
  - the first 16 embedding values (`-0.21392381, 0.16335027, …`) round to the stored bf16 weights
    (`-0.21386719, 0.16308594, …`);
  - the file size equals 3 × 4 bytes × 134.5M (master, exp_avg, exp_avg_sq) plus pickle overhead.

## 2. Mapping onto `build_model` and `torch.optim.AdamW`

| nanotron name | `LlamaForCausalLM` (`build_model`) name |
|---|---|
| `model.token_position_embeddings.pp_block.token_embedding.weight` | `model.embed_tokens.weight` (tied `lm_head.weight`) |
| `model.decoder.{i}.pp_block.input_layernorm.weight` | `model.layers.{i}.input_layernorm.weight` |
| `model.decoder.{i}.pp_block.attn.qkv_proj.weight` rows [0:576 / 576:768 / 768:960] | `model.layers.{i}.self_attn.{q,k,v}_proj.weight` |
| `model.decoder.{i}.pp_block.attn.o_proj.weight` | `model.layers.{i}.self_attn.o_proj.weight` |
| `model.decoder.{i}.pp_block.post_attention_layernorm.weight` | `model.layers.{i}.post_attention_layernorm.weight` |
| `model.decoder.{i}.pp_block.mlp.gate_up_proj.weight` rows [0:1536 / 1536:3072] | `model.layers.{i}.mlp.{gate,up}_proj.weight` |
| `model.decoder.{i}.pp_block.mlp.down_proj.weight` | `model.layers.{i}.mlp.down_proj.weight` |
| `model.final_layer_norm.pp_block.weight` | `model.norm.weight` |

`exp_avg` and `exp_avg_sq` are element-wise, so the same row splits place them exactly. Q/K rows
are not permuted. `rope_interleaved: false` means nanotron rotates half-split pairs, the same
convention as HF's `rotate_half`. That convention is assumed until the kernel's layout check
(§5) confirms it. nanotron's GQA maps query head h to KV head h // 3, the same as HF `repeat_kv`.

**Does the optimizer state map onto AdamW? Yes on everything read so far. The full check is
untested until the Kaggle conversion kernel runs.** Already verified:
- one state per parameter, with names, shapes and dtype fp32;
- one hyperparameter set, whose betas and eps equal what `train()` hard-codes;
- step = 1.6M on the steps read;
- tp = 1 and ZeRO 0, so there is a single unsharded file.

`convert_nanotron.check_optimizer` checks the rest on the whole file. In `auto` mode the
optimizer state is carried only if every check passes:
- all 182 names, keys and shapes;
- one group setting;
- every step equals `last_train_step`;
- moments finite and `exp_avg_sq ≥ 0`;
- bf16(master) equals the stored bf16 weights on ≥ 99.9% of the elements of every tensor.

If any check fails, `auto` writes a **fresh AdamW state** and records why
(`conversion.json` → `optimizer.problems`).

Differences that remain even when the state carries (all documented, none blocking):
- **Weight decay on norms.** nanotron decayed every parameter by 0.01. `train()` puts 1-D
  parameters (the 61 norm weights) in a group with no weight decay.
- **Batch size.** `exp_avg_sq` was estimated at 1,048,576-token batches. Track S uses 262,144
  tokens per step, so per-step gradient noise variance is up to about 4× larger, and the first
  updates are larger than nanotron's would be. β₂ = 0.95 has a time constant of about 20 steps
  (β₁ = 0.9, about 10), so the carried moments are mostly replaced within about 100 steps. That
  is inside the 200-step re-warm. As the reviewer said, the batch change already breaks exact
  continuity, so carrying the optimizer state is a second-order improvement.
- **Numeric format.** nanotron trained in bf16 with fp32 master weights. Track S trains with fp16
  autocast + GradScaler. The carried moments are in loss-gradient units (mean loss per token in
  both), so GradScaler's unscale keeps them comparable.
- **Weights used.** Both outputs are built from the **fp32 master weights** when the optimizer
  state is clean (more precise than the bf16 copies), else from the bf16 weights upcast to fp32.
  `weights_source` in the report says which.

## 3. Fallback: `HuggingFaceTB/SmolLM2-135M-intermediate-checkpoints`

The checkpoints come every 240k steps, in HF format, bf16, with no optimizer state. Branches and
commits (Hub API, 2026-12-27):

| Branch | Commit | Phase |
|---|---|---|
| step-1200000 | `365e069c459ebfd503fa6e1b7a491ca23a0e1d2b` | stable |
| **step-1440000** | **`7d524e6e0203ec6caf26212aa04545791720a7f5`** | **stable: the latest revision before step 1,600,000 (the fallback)** |
| step-1680000 | `0358168bedba488ef105b46bcab4fba876bc4d08` | 80k steps into the 400k-step decay |
| step-1920000 | `7b33576aa44871e16089e3eb7b108639f3cd6f7d` | late decay |

Also on the Hub: step-240000, 480000, 720000 and 960000, and `main` (README only, no
`config.json`). The step-1440000 `config.json` has the same architecture flags as nanotron:
`rms_norm_eps 1e-5`, `rope_theta 10000`, `max_position_embeddings 2048`, `rope_interleaved false`.
The fallback is `train.load.load_model(INTERMEDIATE, revision=<commit>)`, followed by the same
`ckpt.pt` writer with a fresh AdamW state. It is not wired as a CLI path because the nanotron path
is expected to be clean. If the kernel finds otherwise, it is a short addition.

**The released model is not nanotron's `135M/final` config.** `HuggingFaceTB/SmolLM2-135M` at
`93efa2f…` has `rope_theta 100000` and `max_position_embeddings 8192`. nanotron `135M/final`
(step 2,000,000, 2.10T tokens) has 10000 and 2048. The kernel compares the two sets of weights
(§5). Exact equality would verify the converter end to end.

## 4. The Track S config (`track_s_config`) and the re-warm

`ckpt.pt["config"]` is `default_config(...)` plus `data_id`. Every Track S run started from it
must use the same identity keys. Only `SCHEDULE_KEYS` may differ for a branch.

| Key | Value | Why |
|---|---|---|
| `shape` | `smollm2_135m` | matched from `model_config.json` |
| `vocab_size`, `seq` | 49152, 1024 | the checkpoint vocab; §4.1 sets context 1024 (nanotron used 2048) |
| `micro_batch` × `accum` × `seq` | 16 × 16 × 1024 = **262,144 tokens/step** | §4.1 allows 128k–256k tokens; the top of the range is closest to SmolLM2's 1,048,576 |
| **`peak_lr`** | **0.003** | **taken from the checkpoint's own schedule at step 1.6M** (`lr_scheduler.pt` `_last_lr`, cross-checked against `config.yaml`); `ckpt.pt["source"]["peak_lr_source"]` records it. Not rescaled for the 4× smaller batch: §4.1 says re-warm "to the stable LR" |
| `warmup_tokens` | 200 × 262,144 = 52,428,800 | the **200-step re-warm** (§4.1), set by `--rewarm_steps`. Track S counts its own steps and tokens from 0 at the converted checkpoint, so the existing linear warmup in `lr_at` is the re-warm. The first step has LR 0, the same as Track N's step 1 |
| `total_tokens` | = `warmup_tokens` | the converted checkpoint is the start of the re-warm segment |
| `weight_decay` | 0.01 | SmolLM2's own (checkpoint param groups); Track N's 0.1 would be a change of recipe |
| `grad_clip` | 1.0 | SmolLM2's `clip_grad`, same as Track N |
| `seed` | 0 | data order (§4.1: 1 seed in Phase 1) |
| `fused_adamw`, `compile` | true, true | as in the Track N GPU runs. The AdamW groups in `ckpt.pt` carry `fused = fused_adamw` for a CUDA target, which `train()` needs. A fused/unfused mismatch fails at `GradScaler.step` |
| `data_id` | `49e67d57…cbd56` | `train.pretrain.data_id` of `results/stage1/S-manifest.json` (Track S train shards) |

Betas (0.9, 0.95) and eps 1e-8 are hard-coded in `train()` and match the checkpoint. Any of the
choices above can be changed with `--overrides`. The branch configs must then repeat the change.

Suggested use. The branch configs belong to another lane and are not written here:
1. A re-warm run: `train(cfg, out, resume_from=[<converted>/ckpt])` with
   `total_tokens = warmup_tokens`. Its end is the stable checkpoint S, which is arm A.
2. Branches B and C with `init_from=[S]`. B uses `total_tokens = warmup_tokens + 500M` and
   `decay_start_tokens = warmup_tokens`. C uses the same budget at constant LR.

## 5. What the Kaggle job checks (`convert_report.json` → `gates`)

| Gate | Pass condition |
|---|---|
| `val_shards_match_manifest` | every `S/val_mix` shard's sha256 equals the committed manifest |
| `logits_match_reference` | converted HF model vs `reference_forward` (an independent forward on the raw fused nanotron tensors with no `transformers`), 2 × 256 tokens, max abs diff < 1e-3. This checks the splits and the HF config. It shares the RoPE-layout assumption |
| `layout_matches_intermediate` | cosine of the converted pre-decay weights vs HF `step-1440000`, per layer. The chosen Q and K row order must beat the interleaved-pair order, K must beat V, and gate must beat up, in every layer. This is the check that does not share the RoPE assumption |
| `pre_decay_clearly_above_final` | val_mix loss of pre-decay minus the final model (pinned revision, run as released), paired over the same fixed batches: mean > 0 and z > 3 (the smoke run checks the sign only) |
| `pre_decay_close_to_step_1440000` | \|loss(pre-decay) − loss(step-1440000)\| < 0.15 nats. Both are stable-phase checkpoints at LR 3e-3; a mis-converted model scores several nats worse |

The job also records the following, without gating on them:
- nanotron `135M/final` converted by the same code vs the released HF final weights: per-tensor
  max diff and cosine;
- the loss of step-1680000 and of nanotron-final;
- the logits and loss difference between the HF directory and the `ckpt.pt` model (the
  `rms_norm_eps` issue, §6).

Evaluation tokens: by default 64 batches × 8 sequences × 1024 = 524,288 input tokens (523,776
predicted) per model. These are the same fixed batches `train.pretrain.evaluate` draws
(TokenStream seed 10007), not the whole 20M-token set. A full pass would take about 15 CPU-hours
per model (an estimate). **All results are unknown until the Kaggle conversion kernel runs.**

## 6. Changes needed outside `tracks_s/`

1. **`train/pretrain.py` `SHAPES["smollm2_135m"]` should add `rms_norm_eps=1e-5`.** At the moment
   `build_model` uses the `LlamaConfig` default, 1e-6. So a run resumed from `ckpt.pt` trains a
   model whose RMSNorm differs slightly from SmolLM2's, while the HF directory is exact.
   `conversion.json` → `rms_norm_eps.match` reports this, and the job measures its effect on loss
   (`eval.eps_effect`). `SHAPES` is not part of a run's config identity, so the fix changes no
   existing Track N run. `rope_theta` already matches (10000 by default).
2. Track S job specs (re-warm, B, C, merge D) should be generated from the converted
   `ckpt.json` config, the way `configs/make_track_n.py` does for Track N.
3. Pods need the converted `ckpt.pt` (about 1.6 GB: fp32 weights plus two moments) in the Hub
   checkpoint store, or as a Kaggle kernel source. This lane does not upload it.

## Run

```bash
OMP_NUM_THREADS=2 python -m unittest tests.test_tracks_s -v   # CPU tests on tiny synthetic checkpoints, a few seconds
python -m tracks_s.convert_nanotron --nanotron <.../135M/pre-decay> --out <dir> --manifest results/stage1/S-manifest.json
```

The Kaggle commands (smoke, then real; account `second`, CPU, source
`gvivek008/cooldown-phase1-s1-data-s`) are in `convert_job.py`'s docstring. The docstring also
covers the data kernel version. `kaggle kernels output` needs the `/1` pin. `kernel_sources` was
seen to mount a quick-saved data kernel's outputs unversioned (probe kernel
`vivekgupta008/cooldown-phase1-input-after-quicksave`), so `--sources` is given without a version.
