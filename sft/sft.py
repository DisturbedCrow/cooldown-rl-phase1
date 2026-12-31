"""Supervised fine-tuning on gold scratchpads, the SFT arm of Phase 1.5 (W2, W4, W7; PREREG R8).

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

    python -m sft.sft --init PATH --task-config TASKS.json --lr 3e-5 --backend vllm --out runs/sft/B-s0-lr3e-5 \\
        --set val_mix_dir=DIR val_fwe_dir=DIR
"""
import argparse
import copy
import json
import math
from pathlib import Path
import time

from rl import grpo, problems as P
from rl.generation import make_generator, seed_of
from rl.policy import encode, hf_source, load_policy, state_sha256
from tasks import gen

DEFAULTS = dict(
    init=None, revision=None, task_config=None, seed=0, lr=None,
    steps=300, examples_per_step=64, lr_schedule="constant", warmup_steps=0,
    adam_betas=[0.9, 0.999], adam_eps=1e-8, weight_decay=0.0, grad_clip=1.0,
    max_new_tokens=256, eval_every=25, eval_problems=512, eval_samples=8, eval_temperature=1.0, eval_seed=0,
    few_shot=0, few_shot_seed=0, few_shot_sep="\n\n",
    kl_prompts=256, loss_batches=8, loss_batch_size=16, loss_seq=1024, task_examples=512,
    val_mix_dir=None, val_fwe_dir=None,
    backend="hf", micro_batch=16, gen_batch=128, max_model_len=1024, vllm_gpu_memory_utilization=0.30,
    vllm_enforce_eager=True, ckpt_every=25, ckpt_minutes=15.0, keep_checkpoints=2, keep_every=0, label="",
)
NON_IDENTITY_KEYS = ("steps", "ckpt_every", "ckpt_minutes", "keep_checkpoints", "keep_every", "micro_batch",
                     "gen_batch", "vllm_gpu_memory_utilization", "vllm_enforce_eager", "label", "val_mix_dir",
                     "val_fwe_dir")
STEP_FIELDS = ["step", "lr", "loss", "tokens", "grad_norm", "skipped", "grad_scale", "step_s"]


def make_config(**overrides):
    unknown = set(overrides) - set(DEFAULTS)
    if unknown:
        raise SystemExit(f"Unknown config keys: {sorted(unknown)}")
    return {**copy.deepcopy(DEFAULTS), **overrides}


def identity(cfg):
    return {k: v for k, v in cfg.items() if k not in NON_IDENTITY_KEYS}


def validate(cfg):
    if not cfg.get("init"):
        raise SystemExit("init is required")
    if cfg.get("lr") is None or cfg["lr"] < 0:
        raise SystemExit("lr is required (R8 grid 1e-5, 3e-5, 1e-4; 0 only for the no-op regression test)")
    if cfg["lr_schedule"] != "constant" or cfg["warmup_steps"]:
        raise SystemExit("R8: constant LR, no warmup")
    if cfg.get("task_config") is None:
        raise SystemExit("task_config is required (a frozen config written by rl.calibrate)")
    task_cfg = P.load_task_config(cfg["task_config"])
    if "max_new_tokens" in task_cfg and task_cfg["max_new_tokens"] != cfg["max_new_tokens"]:  # R4's frozen value
        raise SystemExit(f"The task config was frozen with max_new_tokens={task_cfg['max_new_tokens']}")
    return task_cfg


def gold_examples(tasks, n, seed, step, marker, tokenizer, eos_id, exclude=()):
    """[(ids, n_prompt)] for step ``step``: the RL prompts of that step with their gold scratchpads."""
    out = []
    for p in P.rl_batch(tasks, n, seed, step, exclude):
        text = p["text"] if marker == gen.DEFAULT_MARKER else p["text"].rsplit(f"\n{gen.DEFAULT_MARKER} ", 1)[0] + \
            f"\n{marker} {p['answer']}"
        if p["text"].endswith(f"\n{marker} {p['answer']}"):  # a bank kind (Phase 1.6 P2.2) already ends with its marker
            text = p["text"]
        prompt = gen.prompt_of(p["question"])
        full, head = encode(tokenizer, text), encode(tokenizer, prompt)
        if full[:len(head)] != head:  # a token merged across the prompt boundary (as analysis.measure.common)
            full = head + encode(tokenizer, text[len(prompt):])
        out.append((full + [eos_id], len(head)))
    return out


def sft_loss(policy, examples, pad_id, use_amp, micro, scaler):
    """Backward of the step's mean solution-token CE (micro-batched); returns (loss, tokens)."""
    import torch
    device = next(policy.parameters()).device
    total_tokens = sum(len(ids) - n_prompt for ids, n_prompt in examples)
    loss_sum = 0.0
    order = sorted(range(len(examples)), key=lambda i: len(examples[i][0]))
    for s in range(0, len(order), micro):
        chunk = [examples[i] for i in order[s:s + micro]]
        width = max(len(ids) for ids, _ in chunk)
        ids = torch.full((len(chunk), width), pad_id, dtype=torch.long)
        mask = torch.zeros((len(chunk), width), dtype=torch.long)
        targets = torch.full((len(chunk), width), -100, dtype=torch.long)
        for r, (row, n_prompt) in enumerate(chunk):
            t = torch.tensor(row, dtype=torch.long)
            ids[r, :len(row)] = t
            mask[r, :len(row)] = 1
            targets[r, n_prompt - 1:len(row) - 1] = t[n_prompt:]
        with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            logits = policy(input_ids=ids.to(device), attention_mask=mask.to(device), use_cache=False).logits
        ce = torch.nn.functional.cross_entropy(logits.float().reshape(-1, logits.shape[-1]),
                                               targets.to(device).reshape(-1), ignore_index=-100, reduction="sum")
        loss = ce / total_tokens
        (scaler.scale(loss) if scaler else loss).backward()
        loss_sum += float(loss.detach())
    return loss_sum, total_tokens


def loss_sets(cfg, tokenizer, vocab):
    """The fixed forgetting loss sets (None for a folder not given)."""
    from analysis.measure import common
    sets = {}
    for name in ("val_mix", "val_fwe"):
        d = cfg.get(f"{name}_dir")
        if d:
            sets[name] = common.val_loss_set(common.find_dir(d), cfg["loss_batches"], cfg["loss_batch_size"],
                                             cfg["loss_seq"], vocab, name=name)
    marker = P.marker_of(cfg["task_config"])
    tok = common.HFTokenizer(tokenizer, getattr(tokenizer, "name_or_path", "tokenizer"))
    ex, info = common.task_examples(tok, cfg["task_examples"], 0, max_len=cfg["loss_seq"], marker=marker)
    sets["tasks"] = common.task_loss_set(ex, info, 16, tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0)
    return sets


def train(cfg, out, max_minutes=660.0, device=None, generator=None, tokenizer=None):
    import torch
    from analysis.measure import common
    from rl.klmeasure import greedy_kl
    from train.load import load_model
    started = time.monotonic()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = make_config(**cfg)
    if generator is not None:
        cfg["backend"] = generator.name
    task_cfg = validate(cfg)
    cfg["task_config"] = task_cfg
    tasks, marker = task_cfg["tasks"], P.marker_of(task_cfg)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.startswith("cuda")
    torch.manual_seed(seed_of(cfg["seed"], "torch"))
    policy, tokenizer, eos_id, pad_id = load_policy(cfg["init"], cfg["revision"], device, tokenizer)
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
    ckpt = grpo.find_checkpoint([out])
    if ckpt is not None:
        saved = json.loads((ckpt / "rl_state.json").read_text())["config"]
        if identity(saved) != identity(cfg):
            diff = sorted(k for k in set(identity(saved)) | set(identity(cfg)) if identity(saved).get(k) != identity(cfg).get(k))
            raise SystemExit(f"Checkpoint {ckpt} was trained with a different config: {diff}")
        loaded, _ = load_model(ckpt, device=device, dtype=torch.float32)
        policy.load_state_dict(loaded.state_dict())
        del loaded
        blob = torch.load(ckpt / "trainer_state.pt", map_location=device, weights_only=False)
        opt.load_state_dict(blob["opt"])
        if scaler and blob["scaler"]:
            scaler.load_state_dict(blob["scaler"])
        state.update({k: blob[k] for k in state})
    resumed_from = state["step"] if ckpt is not None else None
    state["segments"] += 1
    for name in ("steps.jsonl", "eval.jsonl"):  # rows after the checkpoint are dropped (a crash between log and save)
        rows = grpo.read_log_rows(out / name)
        (out / name).write_text("".join(json.dumps(r) + "\n" for r in rows if r["step"] <= state["step"]) if ckpt else "")
    if generator is None:
        source, revision = (hf_source(cfg["init"], cfg["revision"], ref, tokenizer, out / "init_hf")
                            if cfg["backend"] == "vllm" else (None, None))
        generator = make_generator(cfg["backend"], policy, cfg, eos_id, pad_id, use_amp, source, revision)
    evalset = P.eval_problems(tasks, cfg["eval_problems"], cfg["eval_seed"])
    prompter = P.Prompter(tasks, cfg["few_shot"], cfg["few_shot_seed"], cfg["few_shot_sep"],
                          exclude={p["question"] for p in evalset})
    eval_prompts = [encode(tokenizer, prompter.prompt(p)) for p in evalset]
    sets = loss_sets(cfg, tokenizer, policy.config.vocab_size)
    info = {"recipe": "SFT on gold scratchpads of rl_batch(seed, step); mean solution-token CE; R8",
            "init_sha256": init_sha, "eval_questions_hash": seed_of(*[p["question"] for p in evalset]),
            "loss_sets": {k: v.describe() for k, v in sets.items()}, "device": device,
            "versions": grpo.versions(generator), "resumed_from_step": resumed_from}
    (out / "config.json").write_text(json.dumps({**cfg, "run": info}, indent=2) + "\n")

    def log(name, row):
        with (out / name).open("a") as f:
            f.write(json.dumps(row) + "\n")

    def evaluate(step):
        t = time.monotonic()
        policy.eval()
        generator.sync(policy)
        row = grpo.evaluate(generator, evalset, eval_prompts, tokenizer, cfg, step, eos_id)
        row.update(greedy_kl(policy, ref, generator, eval_prompts[:cfg["kl_prompts"]], cfg["max_new_tokens"], pad_id,
                             use_amp))
        with torch.no_grad():
            sq = sum(float(((a.float() - b.float()) ** 2).sum()) for a, b in zip(policy.parameters(), ref.parameters()))
        row["update_norm"] = math.sqrt(sq)
        for name, ls in sets.items():
            row[f"loss_{name}"] = common.mean_loss(policy, ls, device, 8)
        row["eval_s"] = time.monotonic() - t
        policy.train()
        log("eval.jsonl", row)

    if state["step"] == 0 and cfg["eval_every"]:
        evaluate(0)
    exclude = prompter.shot_questions()
    last_ckpt, saved_step = time.monotonic(), state["step"] if ckpt is not None else None
    while state["step"] < cfg["steps"]:
        if (time.monotonic() - started) / 60 >= max_minutes:
            break
        step = state["step"] + 1
        t0 = time.monotonic()
        for group in opt.param_groups:
            group["lr"] = cfg["lr"]
        opt.zero_grad(set_to_none=True)
        examples = gold_examples(tasks, cfg["examples_per_step"], cfg["seed"], step, marker, tokenizer, eos_id, exclude)
        loss, tokens = sft_loss(policy, examples, pad_id, use_amp, cfg["micro_batch"], scaler)
        skipped = 0
        if scaler:
            scaler.unscale_(opt)
        grad_norm = float(torch.nn.utils.clip_grad_norm_(policy.parameters(), cfg["grad_clip"]))
        if scaler:
            before = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            skipped = int(scaler.get_scale() < before)
        elif math.isfinite(grad_norm) and math.isfinite(loss):
            opt.step()
        else:
            skipped = 1
        state["step"], state["skipped"] = step, state["skipped"] + skipped
        log("steps.jsonl", {"step": step, "lr": cfg["lr"], "loss": loss, "tokens": tokens, "grad_norm": grad_norm,
                            "skipped": skipped, "grad_scale": scaler.get_scale() if scaler else None,
                            "step_s": time.monotonic() - t0})
        if cfg["eval_every"] and (step % cfg["eval_every"] == 0 or step == cfg["steps"]):
            evaluate(step)
        if step % cfg["ckpt_every"] == 0 or (time.monotonic() - last_ckpt) / 60 >= cfg["ckpt_minutes"]:
            grpo.save_checkpoint(out, policy, tokenizer, opt, scaler, state, cfg)
            last_ckpt, saved_step = time.monotonic(), step
    if saved_step != state["step"]:
        grpo.save_checkpoint(out, policy, tokenizer, opt, scaler, state, cfg)
    generator.close()
    summary = {**state, "finished": state["step"] >= cfg["steps"], "resumed_from_step": resumed_from,
               "seconds": time.monotonic() - started, "backend": cfg["backend"], "device": device}
    (out / "segment.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--init", required=True)
    p.add_argument("--revision")
    p.add_argument("--task-config", required=True)
    p.add_argument("--lr", type=float, required=True)
    p.add_argument("--backend", required=True, choices=("hf", "vllm"))
    p.add_argument("--out", required=True)
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    p.add_argument("--max_minutes", type=float, default=660.0)
    p.add_argument("--device")
    args = p.parse_args(argv)
    cfg = make_config(init=args.init, revision=args.revision, lr=args.lr, backend=args.backend,
                      task_config=P.load_task_config(args.task_config), **grpo.parse_set(args.set))
    print(json.dumps(train(cfg, args.out, args.max_minutes, args.device)))


if __name__ == "__main__":
    main()
