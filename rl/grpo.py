"""Minimal self-written GRPO with the Dr.-GRPO loss for Stage 4 (brief §6.2). No TRL.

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

    python -m rl.grpo --init PATH_OR_HUB_ID --task-config TASKS.json --lr 1e-5 \\
        --backend vllm --out runs/rl/A-s0-lr1e-5
"""
import argparse
import copy
import csv
import json
import math
import os
from pathlib import Path
import platform
import shutil
import statistics
import subprocess
import time

from rl import problems as P
from rl.generation import make_generator, seed_of
from rl import metrics as M
from rl.metrics import completion_stats, pass_at_k
from rl.policy import completion_logprobs, encode, hf_source, load_policy, max_positions, state_sha256
from tasks import verify

ROOT = Path(__file__).resolve().parents[1]
REWARD_FN = verify.reward  # the hardened verifier itself, not a copy (tests assert identity)

DEFAULTS = dict(
    # model and data
    init=None, revision=None, task_config=None, seed=0,
    # recipe, brief §6.2 (identical across arms)
    group_size=8, prompts_per_step=64, max_new_tokens=256, temperature=1.0, clip=0.2, kl_coef=0.0,
    steps=300, updates_per_batch=1, lr=None, lr_schedule="constant", warmup_steps=0,
    adam_betas=[0.9, 0.999], adam_eps=1e-8, weight_decay=0.0, grad_clip=1.0,
    # evaluation
    eval_every=25, eval_problems=512, eval_samples=8, eval_temperature=1.0, eval_seed=0,
    # few-shot: exploratory SmolLM2 run only (see rl.problems)
    few_shot=0, few_shot_seed=0, few_shot_sep="\n\n",
    # engineering: none of these changes the update
    backend="hf", micro_batch=8, gen_batch=128, grad_ckpt=False, max_model_len=1024,
    vllm_gpu_memory_utilization=0.30, vllm_enforce_eager=True,
    ckpt_every=25, ckpt_minutes=15.0, keep_checkpoints=2, sync_check_every=25, log_rollouts=4, label="",
    # Phase 1.5: checkpoints at multiples of keep_every are never pruned (0 = off, Phase 1's behaviour)
    keep_every=0,
    # Phase 1.6 (P1.2 mechanism control): advantages below this value are raised to it after the group-mean
    # subtraction (0.0 = negative advantages zeroed). None = unchanged, and then the key is not part of a run's
    # identity, so every earlier run and checkpoint keeps its identity.
    advantage_clip_min=None,
)
# May differ between segments of one run (they do not change the math).
NON_IDENTITY_KEYS = ("steps", "ckpt_every", "ckpt_minutes", "keep_checkpoints", "sync_check_every", "log_rollouts",
                     "micro_batch", "gen_batch", "grad_ckpt", "vllm_gpu_memory_utilization", "vllm_enforce_eager",
                     "label", "keep_every")
STEP_FIELDS = ["step", "lr", "loss", "reward_mean", "reward_std", "correct_frac", "format_frac",
               "zero_adv_group_frac", "correct_mixed_group_frac", "repetition_after_marker", "entropy", "kl", "kl_k1", "response_len", "max_len_frac", "repetition_rate",
               "grad_norm", "update_norm", "clip_frac", "grad_scale", "skipped", "gen_tokens",
               "gen_s", "train_s", "sync_s", "step_s", "eval_s", "mem_alloc_gb", "mem_used_gb",
               "sync_err", "sync_err_ref", "eval_pass1_greedy", "eval_pass1", "eval_pass8"]
KL_METHOD = ("frozen fp32 copy of theta_0 on the training device; per-token k3 = exp(d) - d - 1, "
             "d = log pi_0 - log pi_t, on the step's own rollouts (T=1, full distribution); kl = token mean of k3, "
             "kl_k1 = token mean of -d")


def make_config(**overrides):
    unknown = set(overrides) - set(DEFAULTS)
    if unknown:
        raise SystemExit(f"Unknown config keys: {sorted(unknown)}")
    return {**copy.deepcopy(DEFAULTS), **overrides}


def validate(cfg):
    """The task config, after checking the run config; raises SystemExit on anything inconsistent."""
    if not cfg.get("init"):
        raise SystemExit("init (the starting checkpoint) is required")
    if not cfg.get("lr") or cfg["lr"] <= 0:
        raise SystemExit("lr is required: the RL learning rate is a pre-registered sweep value (3e-6, 1e-5, 3e-5)")
    if cfg["group_size"] < 2:
        raise SystemExit("group_size must be at least 2 (the advantage is relative to the group)")
    if cfg["eval_samples"] < 8:
        raise SystemExit("eval_samples must be at least 8 for pass@8")
    if cfg["lr_schedule"] not in ("constant", "linear"):
        raise SystemExit(f"Unknown lr_schedule {cfg['lr_schedule']}")
    if cfg.get("task_config") is None:
        raise SystemExit("task_config is required (the frozen config written by rl.calibrate)")
    task_cfg = P.load_task_config(cfg["task_config"])
    if task_cfg.get("few_shot", 0) != cfg["few_shot"]:
        raise SystemExit(f"The task config was calibrated with few_shot={task_cfg.get('few_shot', 0)}, "
                         f"this run asks for few_shot={cfg['few_shot']}")
    if cfg["few_shot"] and task_cfg.get("few_shot_seed", cfg["few_shot_seed"]) != cfg["few_shot_seed"]:
        raise SystemExit("The task config was calibrated with other few-shot examples (few_shot_seed differs)")
    if "max_new_tokens" in task_cfg and task_cfg["max_new_tokens"] != cfg["max_new_tokens"]:  # Phase 1.5 R4
        raise SystemExit(f"The task config was frozen with max_new_tokens={task_cfg['max_new_tokens']}, "
                         f"this run asks for {cfg['max_new_tokens']}")
    return task_cfg


def group_advantages(rewards):
    """Dr. GRPO advantages: reward minus its group's mean, no std normalisation."""
    return [[r - sum(row) / len(row) for r in row] for row in rewards]


def clip_advantages(advantages, floor):
    """Phase 1.6 P1.2: max(A, floor) per rollout (floor 0.0 zeroes the negative advantages); None returns the input."""
    if floor is None:
        return advantages
    return [[a if a >= floor else floor for a in row] for row in advantages]


def policy_loss(logp, old_logp, adv, normaliser, clip, ref_logp=None, kl_coef=0.0):
    """(this micro-batch's share of the step loss, number of tokens where the clip binds).

    All arguments are 1-D over the micro-batch's completion tokens (``adv`` is
    each sequence's advantage repeated over its tokens). Token losses are summed
    and divided by ``normaliser`` = sequences per step × max_new_tokens, a
    constant: summing the micro-batches gives the Dr.-GRPO loss of the step.
    """
    import torch
    ratio = torch.exp(logp - old_logp)
    unclipped = ratio * adv
    clipped = torch.clamp(ratio, 1.0 - clip, 1.0 + clip) * adv
    per_token = -torch.minimum(unclipped, clipped)
    if kl_coef:
        delta = ref_logp - logp
        per_token = per_token + kl_coef * (torch.exp(delta) - delta - 1.0)
    return per_token.sum() / normaliser, int((clipped < unclipped).sum())


def lr_at(step, cfg):
    """LR of update ``step`` (1-based)."""
    lr = cfg["lr"]
    if cfg["warmup_steps"] and step <= cfg["warmup_steps"]:
        lr *= step / cfg["warmup_steps"]
    if cfg["lr_schedule"] == "linear":
        lr *= 1.0 - (step - 1) / cfg["steps"]
    return lr


# Keys added after runs were trained: absent or None in a saved config means the old behaviour.
NEW_KEYS_DEFAULT_NONE = ("advantage_clip_min",)


def identity(cfg):
    return {k: v for k, v in cfg.items() if k not in NON_IDENTITY_KEYS
            and not (k in NEW_KEYS_DEFAULT_NONE and v is None)}


def _now(use_amp):
    if use_amp:
        import torch
        torch.cuda.synchronize()
    return time.monotonic()


def _finite(x):
    return x if x is not None and math.isfinite(x) else None


def optimise(policy, ref, opt, scaler, prompts, completions, advantages, cfg, step, use_amp, pad_id):
    """One RL step's update over all rollouts (micro-batched, accumulated); returns the step's training metrics."""
    import torch
    device = next(policy.parameters()).device
    seqs = [(prompts[i], completions[i][j], advantages[i][j])
            for i in range(len(prompts)) for j in range(len(completions[i]))]
    order = sorted(range(len(seqs)), key=lambda k: len(seqs[k][0]) + len(seqs[k][1]))
    chunks = [order[s:s + cfg["micro_batch"]] for s in range(0, len(order), cfg["micro_batch"])]
    normaliser = cfg["prompts_per_step"] * cfg["group_size"] * cfg["max_new_tokens"]
    if len(seqs) != cfg["prompts_per_step"] * cfg["group_size"]:
        raise AssertionError(f"{len(seqs)} rollouts, expected {cfg['prompts_per_step'] * cfg['group_size']}")
    lr = lr_at(step, cfg)
    for group in opt.param_groups:
        group["lr"] = lr
    olds, refs = {}, {}
    sums = {"k3": 0.0, "k1": 0.0, "entropy": 0.0, "tokens": 0}
    losses, grad_norms, clipped, skipped = [], [], 0, 0
    for iteration in range(cfg["updates_per_batch"]):
        opt.zero_grad(set_to_none=True)
        total = 0.0
        for ci, chunk in enumerate(chunks):
            p = [seqs[k][0] for k in chunk]
            c = [seqs[k][1] for k in chunk]
            lengths = torch.tensor([len(x) for x in c], device=device)
            adv = torch.repeat_interleave(torch.tensor([seqs[k][2] for k in chunk], device=device), lengths)
            logp, ent = completion_logprobs(policy, p, c, pad_id, use_amp, entropy=iteration == 0)
            if iteration == 0:
                old = logp.detach()
                with torch.no_grad():
                    ref_lp, _ = completion_logprobs(ref, p, c, pad_id, use_amp)
                delta = (ref_lp - old).double()
                sums["k3"] += float((torch.exp(delta) - delta - 1.0).sum())
                sums["k1"] += float((-delta).sum())
                sums["entropy"] += float(ent.double().sum())
                sums["tokens"] += int(lengths.sum())
                if cfg["updates_per_batch"] > 1:
                    olds[ci], refs[ci] = old, ref_lp
            else:
                old, ref_lp = olds[ci], refs[ci]
            loss, n_clipped = policy_loss(logp, old, adv, normaliser, cfg["clip"], ref_lp, cfg["kl_coef"])
            (scaler.scale(loss) if scaler else loss).backward()
            total += float(loss.detach())
            clipped += n_clipped
        if scaler:
            scaler.unscale_(opt)
        grad_norm = float(torch.nn.utils.clip_grad_norm_(policy.parameters(), cfg["grad_clip"]))
        if scaler:
            before = scaler.get_scale()
            scaler.step(opt)  # skips the update itself when a gradient is inf/nan
            scaler.update()
            skipped += int(scaler.get_scale() < before)
        elif math.isfinite(grad_norm) and math.isfinite(total):
            opt.step()
        else:
            skipped += 1
        losses.append(total)
        grad_norms.append(grad_norm)
    with torch.no_grad():
        sq = sum(float(((a.float() - b.float()) ** 2).sum()) for a, b in zip(policy.parameters(), ref.parameters()))
    tokens = max(sums["tokens"], 1)
    return {"lr": lr, "loss": _finite(losses[0]), "grad_norm": _finite(statistics.mean(grad_norms)),
            "skipped": skipped, "grad_scale": scaler.get_scale() if scaler else None,
            "entropy": sums["entropy"] / tokens, "kl": sums["k3"] / tokens, "kl_k1": sums["k1"] / tokens,
            "clip_frac": clipped / (tokens * cfg["updates_per_batch"]), "update_norm": math.sqrt(sq)}


def sync_check(generator, policy, ref, prompts, completions, pad_id, use_amp, count=8):
    """Engine vs policy log-probs on a few of this step's sequences, after the sync (vllm only)."""
    import torch
    if getattr(generator, "shares_weights", True) or not hasattr(generator, "score"):
        return {}
    seqs = [list(p) + list(c) for p, row in zip(prompts, completions) for c in row][:count]
    engine = torch.tensor([x for row in generator.score(seqs) for x in row], dtype=torch.float64)
    heads, tails = [s[:1] for s in seqs], [s[1:] for s in seqs]
    with torch.no_grad():
        mine = completion_logprobs(policy, heads, tails, pad_id, use_amp)[0].double().cpu()
        theirs = completion_logprobs(ref, heads, tails, pad_id, use_amp)[0].double().cpu()
    return {"sync_err": float((engine - mine).abs().mean()), "sync_err_ref": float((engine - theirs).abs().mean())}


def evaluate(generator, evalset, eval_prompts, tokenizer, cfg, step, eos_id):
    """pass@1 greedy, pass@1 and pass@8 at eval_temperature from eval_samples samples, overall and per task."""
    m, n = cfg["max_new_tokens"], cfg["eval_samples"]
    marker = P.marker_of(cfg["task_config"])
    greedy = generator.generate(eval_prompts, 1, 0.0, m, seed=0)
    sampled = generator.generate(eval_prompts, n, cfg["eval_temperature"], m, seed_of(cfg["eval_seed"], "eval"))
    rows = []
    for problem, g, s in zip(evalset, greedy, sampled):
        ok = verify.correct(tokenizer.decode(g[0], skip_special_tokens=True), problem["answer"], marker)
        c = sum(verify.correct(tokenizer.decode(x, skip_special_tokens=True), problem["answer"], marker) for x in s)
        rows.append((f"{problem['kind']}-{problem['size']}", ok, c))

    def summary(subset):
        return {"pass1_greedy": sum(r[1] for r in subset) / len(subset),
                "pass1": statistics.mean(pass_at_k(n, r[2], 1) for r in subset),
                "pass8": statistics.mean(pass_at_k(n, r[2], 8) for r in subset), "problems": len(subset)}

    keys = sorted({r[0] for r in rows})
    sampled_stats = completion_stats([x for s in sampled for x in s], m, eos_id)
    greedy_stats = completion_stats([g[0] for g in greedy], m, eos_id)
    return {"step": step, **summary(rows), "samples": n, "temperature": cfg["eval_temperature"],
            **{f"sampled_{k}": v for k, v in sampled_stats.items()},
            **{f"greedy_{k}": v for k, v in greedy_stats.items()},
            "by_task": {k: summary([r for r in rows if r[0] == k]) for k in keys}}


def read_log_rows(path):
    """Rows of a JSON-lines log. A last line cut by a kill (a Spot eviction mid-write) is dropped; it is always past
    the checkpoint being resumed from. A bad line anywhere else is an error."""
    if not Path(path).exists():
        return []
    lines = [x for x in Path(path).read_text().splitlines() if x.strip()]
    rows = []
    for i, line in enumerate(lines):
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            if i == len(lines) - 1:
                break
            raise
    return rows


class RunLogs:
    """steps.jsonl and steps.csv (same rows), eval.jsonl, rollouts.jsonl; rows after ``keep_through`` dropped."""

    def __init__(self, out, keep_through):
        self.out = Path(out)
        for name in ("steps.jsonl", "eval.jsonl", "rollouts.jsonl"):
            path = self.out / name
            rows = read_log_rows(path)
            path.write_text("".join(json.dumps(r) + "\n" for r in rows if r["step"] <= keep_through))
        with (self.out / "steps.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=STEP_FIELDS, extrasaction="ignore")
            writer.writeheader()
            for line in (self.out / "steps.jsonl").read_text().splitlines():
                writer.writerow(json.loads(line))

    def _append(self, name, row):
        with (self.out / name).open("a") as f:
            f.write(json.dumps(row) + "\n")

    def step(self, row):
        self._append("steps.jsonl", row)
        with (self.out / "steps.csv").open("a", newline="") as f:
            csv.DictWriter(f, fieldnames=STEP_FIELDS, extrasaction="ignore").writerow(row)

    def eval(self, row):
        self._append("eval.jsonl", row)

    def rollouts(self, rows):
        for row in rows:
            self._append("rollouts.jsonl", row)


def find_checkpoint(folders):
    """Newest complete checkpoint directory (rl_state.json + trainer_state.pt) under the folders, or None."""
    best = None
    for folder in folders:
        if not Path(folder).exists():
            continue
        for path in Path(folder).rglob("rl_state.json"):
            d = path.parent
            if d.name.endswith(".tmp") or not (d / "trainer_state.pt").exists():
                continue
            try:  # a power cut (Spot eviction) can leave a renamed checkpoint with empty files: skip it, use the previous
                if (d / "trainer_state.pt").stat().st_size == 0:
                    continue
                step = json.loads(path.read_text())["step"]
            except (json.JSONDecodeError, KeyError, OSError):
                continue
            if best is None or step > best[0]:
                best = (step, d)
    return best[1] if best else None


def save_checkpoint(out, policy, tokenizer, opt, scaler, state, cfg):
    """checkpoints/step_NNNNNN: an HF model directory plus the trainer state; written atomically, old ones pruned."""
    import torch
    folder = Path(out) / "checkpoints"
    final = folder / f"step_{state['step']:06d}"
    tmp = final.with_name(final.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    policy.save_pretrained(tmp, safe_serialization=True)
    if hasattr(tokenizer, "save_pretrained"):
        tokenizer.save_pretrained(tmp)
    torch.save({"opt": opt.state_dict(), "scaler": scaler.state_dict() if scaler else None, **state},
               tmp / "trainer_state.pt")
    (tmp / "rl_state.json").write_text(json.dumps({**state, "config": cfg}, indent=2) + "\n")
    for f in tmp.rglob("*"):  # on disk before the rename, so a power cut cannot leave empty files under the final name
        if f.is_file():
            with open(f, "rb") as fh:
                os.fsync(fh.fileno())
    shutil.rmtree(final, ignore_errors=True)
    os.replace(tmp, final)
    dfd = os.open(folder, os.O_RDONLY)
    try:
        os.fsync(dfd)
    finally:
        os.close(dfd)
    done = sorted(d for d in folder.glob("step_*") if not d.name.endswith(".tmp"))
    keep_every = cfg.get("keep_every") or 0
    for old in done[:-cfg["keep_checkpoints"]]:
        if keep_every and int(old.name.split("_")[1]) % keep_every == 0:
            continue  # a boundary checkpoint (Phase 1.5 R1/R2): kept with its optimizer state
        shutil.rmtree(old)
    return final


def versions(generator):
    import torch
    import transformers
    sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=False)
    out = {"python": platform.python_version(), "torch": torch.__version__, "transformers": transformers.__version__,
           "code_sha": sha.stdout.strip() or None}
    if getattr(generator, "version", None):
        out["vllm"] = generator.version
    if getattr(generator, "dropped_kwargs", None):
        out["vllm_dropped_kwargs"] = generator.dropped_kwargs
    return out


def train(cfg, out, resume_from=(), max_minutes=660.0, max_steps_this_segment=None, device=None,
          generator=None, tokenizer=None):
    """Run GRPO until cfg['steps'], the time limit or the segment's step limit; resumes from a checkpoint if one exists.

    ``generator`` and ``tokenizer`` replace the configured backend and the
    pinned SmolLM2 tokenizer (CPU tests pass stubs; the generator's ``name`` is
    recorded as the backend).
    """
    import torch
    from train.load import load_model
    started = time.monotonic()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = make_config(**{k: v for k, v in cfg.items()})
    if generator is not None:
        cfg["backend"] = generator.name
    task_cfg = validate(cfg)
    cfg["task_config"] = task_cfg
    tasks = task_cfg["tasks"]
    marker = P.marker_of(task_cfg)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.startswith("cuda")
    torch.manual_seed(seed_of(cfg["seed"], "torch"))
    policy, tokenizer, eos_id, pad_id = load_policy(cfg["init"], cfg["revision"], device, tokenizer)
    if cfg["grad_ckpt"]:
        policy.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    ref = copy.deepcopy(policy).eval()
    ref.requires_grad_(False)
    init_sha = state_sha256(ref)
    decay = [p for p in policy.parameters() if p.dim() >= 2]
    no_decay = [p for p in policy.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": cfg["weight_decay"]},
                             {"params": no_decay, "weight_decay": 0.0}],
                            lr=cfg["lr"], betas=tuple(cfg["adam_betas"]), eps=cfg["adam_eps"])
    scaler = torch.amp.GradScaler("cuda") if use_amp else None
    state = {"step": 0, "skipped": 0, "segments": 0}
    resumed_from = None
    ckpt = find_checkpoint([out, *resume_from])
    if ckpt is not None:
        saved = json.loads((ckpt / "rl_state.json").read_text())["config"]
        if identity(saved) != identity(cfg):
            diff = sorted(k for k in set(identity(saved)) | set(identity(cfg))
                          if identity(saved).get(k) != identity(cfg).get(k))
            raise SystemExit(f"Checkpoint {ckpt} was trained with a different config: {diff}")
        loaded, _ = load_model(ckpt, device=device, dtype=torch.float32)
        policy.load_state_dict(loaded.state_dict())
        del loaded
        blob = torch.load(ckpt / "trainer_state.pt", map_location=device, weights_only=False)
        opt.load_state_dict(blob["opt"])
        if scaler and blob["scaler"]:
            scaler.load_state_dict(blob["scaler"])
        state.update({k: blob[k] for k in state})
        resumed_from = state["step"]
        parent = ckpt.parent.parent
        if parent.resolve() != out.resolve():
            for name in ("steps.jsonl", "eval.jsonl", "rollouts.jsonl"):
                if (parent / name).exists():
                    shutil.copy(parent / name, out / name)
    state["segments"] += 1
    logs = RunLogs(out, keep_through=state["step"] if ckpt is not None else -1)

    if generator is None:
        source, revision = None, None
        if cfg["backend"] == "vllm":
            source, revision = hf_source(cfg["init"], cfg["revision"], ref, tokenizer, out / "init_hf")
        generator = make_generator(cfg["backend"], policy, cfg, eos_id, pad_id, use_amp, source, revision)
    t = _now(use_amp)
    generator.sync(policy)  # a resumed run's engine starts from the resumed weights
    first_sync_s = _now(use_amp) - t

    evalset = P.eval_problems(tasks, cfg["eval_problems"], cfg["eval_seed"])
    prompter = P.Prompter(tasks, cfg["few_shot"], cfg["few_shot_seed"], cfg["few_shot_sep"],
                          exclude={p["question"] for p in evalset})
    exclude = prompter.shot_questions()
    eval_prompts = [encode(tokenizer, prompter.prompt(p)) for p in evalset]
    limit = min(x for x in (max_positions(policy), cfg["max_model_len"]) if x)

    def check_length(prompt_ids):
        longest = max(len(p) for p in prompt_ids)
        if longest + cfg["max_new_tokens"] > limit:
            raise SystemExit(f"A prompt of {longest} tokens + {cfg['max_new_tokens']} new tokens exceeds {limit}")

    check_length(eval_prompts)
    info = {"reward_fn": f"{REWARD_FN.__module__}.{REWARD_FN.__qualname__}", "kl_method": KL_METHOD,
            "loss": "dr_grpo: sum of token losses / (prompts_per_step * group_size * max_new_tokens)",
            "loss_normaliser": cfg["prompts_per_step"] * cfg["group_size"] * cfg["max_new_tokens"],
            "exploratory": cfg["few_shot"] > 0 or "exploratory" in cfg["label"],
            "init_sha256": init_sha, "eval_questions_hash": seed_of(*[p["question"] for p in evalset]),
            "device": device, "versions": versions(generator), "resumed_from_step": resumed_from,
            "first_sync_s": first_sync_s}
    (out / "config.json").write_text(json.dumps({**cfg, "run": info}, indent=2) + "\n")

    if state["step"] == 0 and cfg["eval_every"]:
        t = _now(use_amp)
        row = evaluate(generator, evalset, eval_prompts, tokenizer, cfg, 0, eos_id)
        logs.eval({**row, "eval_s": _now(use_amp) - t})

    last_ckpt, saved_step, steps_here = time.monotonic(), state["step"] if ckpt is not None else None, 0
    ckpt_seconds = []
    group, per_step = cfg["group_size"], cfg["prompts_per_step"]
    while state["step"] < cfg["steps"]:
        if (time.monotonic() - started) / 60 >= max_minutes:
            break
        if max_steps_this_segment is not None and steps_here >= max_steps_this_segment:
            break
        step = state["step"] + 1
        t0 = _now(use_amp)
        batch = P.rl_batch(tasks, per_step, cfg["seed"], step, exclude)
        prompt_ids = [encode(tokenizer, prompter.prompt(p)) for p in batch]
        check_length(prompt_ids)
        completions = generator.generate(prompt_ids, group, cfg["temperature"], cfg["max_new_tokens"],
                                         seed_of(cfg["seed"], "rollout", step))
        t1 = _now(use_amp)
        texts = [[tokenizer.decode(c, skip_special_tokens=True) for c in row] for row in completions]
        rewards = [[REWARD_FN(text, problem["answer"], marker) for text in row] for row, problem in zip(texts, batch)]
        advantages = clip_advantages(group_advantages(rewards), cfg["advantage_clip_min"])
        metrics = optimise(policy, ref, opt, scaler, prompt_ids, completions, advantages, cfg, step, use_amp, pad_id)
        t2 = _now(use_amp)
        generator.sync(policy)
        t3 = _now(use_amp)
        state["step"] = step
        state["skipped"] += metrics["skipped"]
        steps_here += 1
        flat = [r for row in rewards for r in row]
        row = {"step": step, **metrics, "reward_mean": statistics.mean(flat), "reward_std": statistics.pstdev(flat),
               "correct_frac": sum(r == 1.0 for r in flat) / len(flat),
               "format_frac": sum(r > 0 for r in flat) / len(flat),
               "zero_adv_group_frac": sum(len(set(r)) == 1 for r in rewards) / len(rewards),
               "correct_mixed_group_frac": M.correct_mixed_group_frac(rewards),
               "repetition_after_marker": M.repetition_after_marker(
                   [x for row in texts for x in row], lambda s: encode(tokenizer, s), marker),
               **completion_stats([c for row in completions for c in row], cfg["max_new_tokens"], eos_id),
               "gen_tokens": sum(len(c) for row in completions for c in row),
               "gen_s": t1 - t0, "train_s": t2 - t1, "sync_s": t3 - t2, "step_s": t3 - t0}
        if cfg["sync_check_every"] and step % cfg["sync_check_every"] == 0:
            row.update(sync_check(generator, policy, ref, prompt_ids, completions, pad_id, use_amp))
        if use_amp:
            free, total = torch.cuda.mem_get_info()
            row.update(mem_alloc_gb=torch.cuda.max_memory_allocated() / 1e9, mem_used_gb=(total - free) / 1e9)
        if cfg["eval_every"] and (step % cfg["eval_every"] == 0 or step == cfg["steps"]):
            t = _now(use_amp)
            result = evaluate(generator, evalset, eval_prompts, tokenizer, cfg, step, eos_id)
            row["eval_s"] = _now(use_amp) - t
            logs.eval({**result, "eval_s": row["eval_s"]})
            row.update(eval_pass1_greedy=result["pass1_greedy"], eval_pass1=result["pass1"],
                       eval_pass8=result["pass8"])
        logs.step(row)
        logs.rollouts([{"step": step, "kind": p["kind"], "size": p["size"], "question": p["question"],
                        "answer": p["answer"], "completion": texts[i][0], "reward": rewards[i][0]}
                       for i, p in enumerate(batch[:cfg["log_rollouts"]])])
        if step % cfg["ckpt_every"] == 0 or (time.monotonic() - last_ckpt) / 60 >= cfg["ckpt_minutes"]:
            t = time.monotonic()
            save_checkpoint(out, policy, tokenizer, opt, scaler, state, cfg)
            last_ckpt, saved_step = time.monotonic(), step
            ckpt_seconds.append(last_ckpt - t)
    if saved_step != state["step"]:
        t = time.monotonic()
        save_checkpoint(out, policy, tokenizer, opt, scaler, state, cfg)
        ckpt_seconds.append(time.monotonic() - t)
    generator.close()
    summary = {**state, "finished": state["step"] >= cfg["steps"], "resumed_from_step": resumed_from,
               "steps_this_segment": steps_here, "seconds": time.monotonic() - started,
               "ckpt_seconds": ckpt_seconds, "backend": cfg["backend"], "device": device}
    (out / "segment.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def parse_set(items):
    """key=value pairs; values parsed as JSON when they parse, else kept as strings."""
    out = {}
    for item in items:
        key, _, value = item.partition("=")
        try:
            out[key] = json.loads(value)
        except ValueError:
            out[key] = value
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--init", required=True, help="Track N ckpt.pt / run folder / snapshot, HF dir, or hub id")
    p.add_argument("--revision", help="hub revision of --init")
    p.add_argument("--task-config", required=True, help="frozen task config JSON from rl.calibrate")
    p.add_argument("--lr", type=float, required=True, help="RL learning rate (pre-registered: 3e-6, 1e-5, 3e-5)")
    p.add_argument("--backend", required=True, choices=("hf", "vllm"),
                   help="generation backend; use the same one for every arm in a comparison")
    p.add_argument("--out", required=True)
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="other config values (DEFAULTS keys)")
    p.add_argument("--resume_from", nargs="*", default=[])
    p.add_argument("--max_minutes", type=float, default=660.0)
    p.add_argument("--max_steps_this_segment", type=int)
    p.add_argument("--device")
    args = p.parse_args(argv)
    cfg = make_config(init=args.init, revision=args.revision, lr=args.lr, backend=args.backend,
                      task_config=P.load_task_config(args.task_config), **parse_set(args.set))
    print(json.dumps(train(cfg, args.out, args.resume_from, args.max_minutes, args.max_steps_this_segment,
                           args.device)))


if __name__ == "__main__":
    main()
