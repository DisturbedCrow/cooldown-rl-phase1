# 1. Question, design, and how each number is measured

## The question and the arms

*From [`docs/phase15/FOR_REVIEWERS.md`](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/docs/phase15/FOR_REVIEWERS.md), section “The question and the arms”.*


- **Question:** does skipping the learning-rate cooldown at the end of pretraining make a base model easier to improve with RL afterwards (more plasticity), or does it only change where the model starts? A second question, from the literature: does a cooled-down model forget more when it is fine-tuned?
- **Model:** Track N, an 81M Llama trained on 1B tokens (seeds 0–5). Track S: SmolLM2-135M, one pretraining seed.
- **Arms (all branch from the same stable run at 0.8B tokens):** A = the stable run itself (no cooldown, 0.8B tokens); B = linear LR cooldown over the last 0.2B tokens; C = constant LR for the same 0.2B tokens; D = uniform average of C's 20 snapshots; E05/E10/E25/E50 = cooldown over the last 5/10/25/50% of the 0.2B tokens.
- **RL:** Dr. GRPO on synthetic tasks (3-digit multiplication, sorting 8 numbers), pass@1 on 512 held-out problems, 8 samples each. **SFT:** on solutions to the same tasks. **Forgetting:** Δ `val_fwe`, the change in held-out FineWeb-Edu loss (nats); also Δ `val_mix` (the pretraining mix).

## Common definitions (every rule)

*From [configs/phase15/PREREG.md](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/configs/phase15/PREREG.md), section “Common definitions (every rule)”.*


- **Metric.** `pass1` of `eval.jsonl` (pass@1 at T = 1 from 8 samples, 512 held-out test-split problems of the run's frozen task config, `eval_seed` 0), mean over the 3 pretraining seeds of an arm ("seed mean"). Greedy pass@1 and pass@8 are reported beside it and drive nothing.
- **Arm at an LR** = the 3 runs (seeds 0, 1, 2; seeds 3–5 added in W6) with the same task config, init arm and RL LR.
- **Step grid.** Evals every 25 steps and at step 0. A *boundary* is a step S that is a multiple of 300.
- Every rule application appends one JSON line to `results/phase15/decisions.jsonl` (`time, rule, inputs, outcome, runs_affected`), written by `analysis/phase15/decide.py`, never by hand.

## How the measured quantities are computed

- **pass@1, pass@8:** 512 held-out problems (`test` split), 8 samples at T = 1.0, unbiased estimator; also greedy pass@1. Every 25 steps and at step 0 (`rl/grpo.py` `evaluate`, `sft/sft.py` `evaluate`).
- **‖Δθ‖ (`update_norm`):** ‖`θ_t` − `θ_0`‖₂ over all parameters, against a frozen fp32 copy of `θ_0` (RL: `steps.jsonl` every step; SFT: `eval.jsonl` every 25 steps).
- **KL:** RL: k3 estimator of KL(`π_t` ‖ `π_0`) on each step's own rollouts (`kl` in `steps.jsonl`); SFT and W1: `kl_exact` on fixed prompts.
- **Δ `val_fwe` / Δ `val_mix`:** mean token cross-entropy on fixed held-out FineWeb-Edu / pretraining-mix batches (fp32, identical tokens before and after), after − before. SFT: logged every 25 steps in `eval.jsonl` (`loss_val_fwe`, `loss_val_mix`). RL: measured once on the step-300 final by W1 / W1b / W1c (`analysis.measure`, `loss.json` with models `pre` and `post`).
- **Matched update norm (A29.1):** SFT: `‖Δθ‖*` = min of B's and C's step-300 norms; each arm's Δ `val_fwe` read where its own ‖Δθ‖ first reaches `‖Δθ‖*` (linear between 25-step eval points). RL: direct matches (C's LR chosen so its step-300 norm equals B's: A32.2, A33.1) or C interpolated linearly in norm between two of its finals (A29.2, A33.2).
- **Matched accuracy (G3):** `a*` = min of B's and C's step-300 pass@1; each arm's Δ `val_fwe` where its pass@1 first reaches `a*`.
- **Statistics:** paired by pretraining seed; one-sided t (df = n − 1); Holm over the SFT LRs {3e-5, 1e-4, 3e-4} for the primary statistic; a one-sided sign test over all seed × LR pairs; the pre-registered “2-sd rule” (mean > 2 × paired sd) is an effect-size bar, reported beside the tests.

## Training recipes (code docstrings, verbatim)

**Pretraining LR schedule** (`train/pretrain.py`, `lr_at`):

```text
Warmup, then constant, then an optional decay window measured in tokens.

decay_start_tokens=None gives a constant schedule (arms A and C). A window
from decay_start_tokens to total_tokens gives B (linear to 0), B' (1-sqrt),
E (late start) and F (decay_floor=0.1).
```

**RL (Dr. GRPO)** (`rl/grpo.py` module docstring):

```text
Minimal self-written GRPO with the Dr.-GRPO loss for Stage 4 (brief §6.2). No TRL.

The brief prefers TRL's GRPOTrainer and allows "a minimal self-written GRPO
loop"; this is that loop, written out so every term of the update is visible
and identical for every arm. Nothing here imports TRL; vLLM is imported only
inside the vllm generation backend (``rl.generation``).

Recipe — config values whose defaults are brief §6.2
----------------------------------------------------
group 8 × 64 prompts per step (512 rollouts), ≤ 256 new tokens, temperature
1.0, clip 0.2, KL coefficient 0, 300 steps; eval every 25 steps (and at step 0)
on 512 held-out ``test``-split problems: pass@1 greedy, and pass@1 and pass@8
at T = 1.0 from 8 samples (unbiased estimator). RL prompts come from the
``train`` split (``rl.problems``). The RL learning rate has no default and is a
required argument: the pre-registered sweep is {3e-6, 1e-5, 3e-5}.

Loss (Dr. GRPO, Liu et al. 2025, arXiv:2503.20783)
---------------------------------------------------
    A_i = r_i - mean(r over the group of i)              no division by the group std
    ρ_t = π_θ(o_t | ·) / π_old(o_t | ·)
    L   = -(1 / (N · L_max)) Σ_i Σ_t min(ρ_t A_i, clip(ρ_t, 1-ε, 1+ε) A_i)
          [+ β (1 / (N · L_max)) Σ_i Σ_t k3_t   when kl_coef = β > 0]

N = prompts_per_step × group_size and L_max = max_new_tokens: token losses are
summed and divided by this constant, never by a sequence's own length, so the
gradient on a token does not depend on how long its sequence is
(``policy_loss``; a CPU test checks it). With ``updates_per_batch`` = 1 (the
default, as in TRL) there is one optimizer step per batch of rollouts, so
π_old = π_θ at the gradient step, ρ = 1 and the clip never binds; it is in the
loss so that ``updates_per_batch`` > 1 is only a config change.

Rewards are ``tasks.verify.reward`` (1.0 correct, 0.1 well-formed integer
field, 0) on the decoded completion only, never the prompt (``REWARD_FN``).

KL(π_t ‖ π_0) is measured although its coefficient is 0, with a **frozen fp32
copy of θ_0 kept on the training device** (stored reference log-probs cannot
work: every step's rollouts are new). On each step's own rollouts — samples of
π_t at T = 1 from the full distribution — per token Δ = log π_0 - log π_t and
k3 = e^Δ - Δ - 1 (unbiased and ≥ 0); ``kl`` is its mean over completion tokens
and ``kl_k1`` the mean of -Δ. The same copy gives ``update_norm`` = ‖θ_t - θ_0‖
in fp32 (an fp16 copy's rounding would swamp small RL updates).

Numerics and memory plan (15 GB T4, 135M model)
-----------------------------------------------
fp32 master weights, fp16 autocast, GradScaler, fp32 log-softmax; never bf16
(the T4 has none). Gradients accumulate over micro-batches of ``micro_batch``
sequences, sorted by length, into one optimizer step per RL step over all 512
rollouts. Budget: policy + grads + AdamW ≈ 2.2 GB, θ_0 copy 0.54 GB, vLLM
``vllm_gpu_memory_utilization`` 0.30 × 15 GB ≈ 4.6 GB (fp16 weights + KV
cache), activations of 8 sequences × ≤ 512 tokens plus their fp32 logits
(completion tokens × 49,152 vocab) ≈ 3 GB, so ≈ 10–11 GB. The LM head runs only
on completion positions (``rl.policy``). ``grad_ckpt`` trades compute for
activation memory if the smoke's peak says so. The hf backend generates in
chunks of ``gen_batch`` sequences.

Optimizer: AdamW β = (0.9, 0.999), ε = 1e-8, weight decay 0, grad-norm clip
1.0, constant LR with no warmup, fresh state. These are TRL's GRPO defaults
except the schedule: TRL decays linearly, but a decaying RL LR is a cooldown of
the RL run itself, so the default is constant (``lr_schedule="linear"`` and
``warmup_steps`` are switches).

Generation backend: ``vllm`` (colocated on the training GPU, fp16, weights
synced after every optimizer step) or ``hf`` (batched ``model.generate``).
**The same backend must be used for every arm in a comparison**: it is
recorded in config.json and a resumed run refuses a different one.

Outputs (``--out``): config.json; steps.jsonl and steps.csv (one row per step,
``STEP_FIELDS``); eval.jsonl; rollouts.jsonl (a few decoded samples per step);
checkpoints/step_NNNNNN/ (HF ``save_pretrained`` + trainer_state.pt + the
tokenizer; the newest ``keep_checkpoints`` are kept); segment.json. Rerunning
the command (or ``--resume_from`` a previous segment's output) resumes from the
newest checkpoint at the right step; log rows after it are dropped first.

Untested until the T4 smoke (``rl.smoke``): the vllm backend and its weight
sync, CUDA timings and memory, and the fp16 GradScaler path (CPU runs fp32).

    python -m rl.grpo --init PATH_OR_HUB_ID --task-config TASKS.json --lr 1e-5 \
        --backend vllm --out runs/rl/A-s0-lr1e-5
```

**SFT** (`sft/sft.py` module docstring):

```text
Supervised fine-tuning on gold scratchpads, the SFT arm of Phase 1.5 (W2, W4, W7; PREREG R8).

Recipe (config values whose defaults are R8): constant LR (no warmup), AdamW β (0.9, 0.999), ε 1e-8, weight decay
0, grad-norm clip 1.0, 300 steps × 64 gold examples per step. The examples of step k are **the RL prompts of step
k**, ``rl.problems.rl_batch(tasks, 64, seed, k)`` (train split, the frozen task config), each with its gold scratchpad
(``tasks.gen.format_example`` with the config's marker), encoded exactly as in pretraining
(``tokenize(text, add_special_tokens=False) + [EOS]``). Loss = mean next-token cross-entropy over the solution tokens
(everything after ``A:``, plus EOS) of the step's 64 examples: summed over micro-batches, divided by the step's
solution-token count. fp32 master weights, fp16 autocast + GradScaler on CUDA, fp32 log-softmax (as rl.grpo).

Evaluation every ``eval_every`` steps and at step 0, the same as rl.grpo's (reused, not copied): pass@1 greedy,
pass@1 and pass@8 at T = 1 from 8 samples on the 512 held-out test-split problems of the frozen config
(``eval_seed`` 0); plus, for the forgetting and SFT-vs-RL comparisons:
- ``kl_exact``: KL(π_t ‖ π_0), exact per token over the vocabulary along π_t's greedy completions of the first
  ``kl_prompts`` (256) eval prompts (``rl.klmeasure``; W1 measures RL finals the same way);
- ``update_norm`` ‖θ_t − θ_0‖ in fp32 (a frozen fp32 copy of θ_0, as rl.grpo);
- ``loss_val_mix``, ``loss_val_fwe``, ``loss_tasks``: ``analysis.measure.common`` losses (fp32, math SDPA) on fixed
  sets (``loss_batches`` × ``loss_batch_size`` × 1,024 tokens of val_mix / val_fwe with seed 4242; the first
  ``task_examples`` test-split task examples of every pretraining kind), identical at every eval and across arms.

Outputs (``--out``): config.json (``run.init_sha256``, ``eval_questions_hash``, versions), steps.jsonl, eval.jsonl,
checkpoints/step_NNNNNN (rl.grpo's format; resumable; ``keep_every`` boundaries kept), segment.json. Rerunning the
command resumes from the newest checkpoint; a different recipe refuses to resume.

    python -m sft.sft --init PATH --task-config TASKS.json --lr 3e-5 --backend vllm --out runs/sft/B-s0-lr3e-5 \
        --set val_mix_dir=DIR val_fwe_dir=DIR
```

## Where everything is

*From [`docs/phase15/FOR_REVIEWERS.md`](https://github.com/DisturbedCrow/cooldown-rl-phase1/blob/master/docs/phase15/FOR_REVIEWERS.md), section “Where everything is”.*


| what | where |
| --- | --- |
| Pre-registration, rules R1–R9, gates G2–G6 (verbatim), amendments A1–A30 (dated, each says what had been seen) | `configs/phase15/PREREG.md` |
| Every rule application with inputs and outcome | `results/phase15/decisions.jsonl` |
| The report (verdict, reasons, every table, figures) | `docs/PHASE15.md` (built by `tools/build_phase15.py`) |
| Per-wave tables | `analysis/phase15/*.md`, each generated by the `.py` of the same name |
| Robustness of the forgetting claims (A28–A29) | `analysis/phase15/ROBUST.md` (`analysis/phase15/robust.py`) |
| Same-direction probe (A30) | `analysis/phase15/PROBE.md` (`analysis/phase15/probe.py`, `tools/p15_probe.py`) |
| Dose mediation, incl. seed-stratified (A29.4) | `analysis/phase15/MEDIATION.md` |
| Raw per-run logs (eval.jsonl every 25 steps, steps.jsonl every step, config.json, segment.json) | `results/phase15/<wave>/<run>/`, Phase 1's in `results/stage4/` |
| Spend per wave; checkpoint inventory | `analysis/phase15/SPEND.md`, `analysis/phase15/HUB.md` |
| Checkpoints | Hugging Face `vivek008g/cooldown-rl-phase1-ckpts` (public); see HUB.md for what is not there and why |
| Status, open decisions, deliverables | `STATUS.md` |
