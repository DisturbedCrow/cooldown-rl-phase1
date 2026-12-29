"""Resumable fp16 pretraining loop for the Phase 1 model shapes.

One process trains one arm on one GPU. Everything that decides the next update
(weights, optimizer, GradScaler, step, tokens seen) is in the checkpoint, and
the data for step k depends only on (seed, k), so a run resumed from a parent
kernel's checkpoint continues the same stream.
"""
import argparse
import csv
import fcntl
import json
import math
import os
from pathlib import Path
import shutil
import signal
import time

SHAPES = {
    "tiny": dict(hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                 num_attention_heads=4, num_key_value_heads=4),
    "nano_50m": dict(hidden_size=640, intermediate_size=1728, num_hidden_layers=10,
                     num_attention_heads=10, num_key_value_heads=10),
    "smollm2_135m": dict(hidden_size=576, intermediate_size=1536, num_hidden_layers=30,
                         num_attention_heads=9, num_key_value_heads=3, rms_norm_eps=1e-5),  # = SmolLM2's config
}
# nonfinite: cumulative count of non-finite steps so far; time: unix seconds at the end of the step.
LOG_FIELDS = ["step", "tokens", "lr", "loss", "grad_norm", "tok_per_s", "mem_gb", "nonfinite", "time"]
# Keys that may differ between a stable checkpoint and the branches made from
# it (brief §5: arms differ only in the LR schedule). data_dir is a mount path
# that differs between kernels; the data itself is compared by data_id.
SCHEDULE_KEYS = ("total_tokens", "decay_start_tokens", "decay_shape", "decay_floor")
NON_IDENTITY_KEYS = ("data_dir", "eval_dirs", "eval_every_tokens", "eval_batches", "final_eval_batches",
                     "snapshot_tokens")


def data_id(data_dir):
    """sha256 over the shard hashes in the track manifest, or None without data."""
    import hashlib
    if not data_dir:
        return None
    for manifest in [Path(data_dir).parent / "manifest.json", *Path(data_dir).rglob("manifest.json")]:
        if manifest.exists():
            files = json.loads(manifest.read_text())["files"]
            joined = "".join(f["file"] + f["sha256"] for f in files if "/train/" in "/" + f["file"])
            return hashlib.sha256(joined.encode()).hexdigest()
    return None


def lr_at(tokens, cfg):
    """Warmup, then constant, then an optional decay window measured in tokens.

    decay_start_tokens=None gives a constant schedule (arms A and C). A window
    from decay_start_tokens to total_tokens gives B (linear to 0), B' (1-sqrt),
    E (late start) and F (decay_floor=0.1).
    """
    peak, warm = cfg["peak_lr"], cfg["warmup_tokens"]
    if warm and tokens < warm:
        return peak * tokens / warm
    start = cfg.get("decay_start_tokens")
    if start is None or tokens < start:
        return peak
    span = max(cfg["total_tokens"] - start, 1)
    frac = min((tokens - start) / span, 1.0)
    shape = 1.0 - math.sqrt(frac) if cfg.get("decay_shape") == "1-sqrt" else 1.0 - frac
    floor = cfg.get("decay_floor", 0.0)
    return peak * (floor + (1.0 - floor) * shape)


class TokenStream:
    """Batch for (seed, index) from memmap shards, or seeded random ids with no data."""

    def __init__(self, data_dir, vocab_size, seq, seed):
        import numpy as np
        self.np, self.vocab_size, self.seq, self.seed = np, vocab_size, seq, seed
        self.shards = []
        if data_dir:
            for path in sorted(Path(data_dir).rglob("*.bin")):
                self.shards.append(np.memmap(path, dtype=np.uint16, mode="r"))
            if not self.shards:
                raise SystemExit(f"No *.bin token shards under {data_dir}")
            self.sizes = np.array([len(s) - seq - 1 for s in self.shards])
            if (self.sizes <= 0).any():
                raise SystemExit("A token shard is shorter than one sequence")

    def batch(self, index, batch_size):
        import torch
        rng = self.np.random.default_rng([self.seed, index])
        if not self.shards:
            ids = rng.integers(0, self.vocab_size, size=(batch_size, self.seq), dtype=self.np.int64)
            return torch.from_numpy(ids)
        which = rng.choice(len(self.shards), size=batch_size, p=self.sizes / self.sizes.sum())
        rows = []
        for shard_index in which:
            offset = int(rng.integers(0, self.sizes[shard_index]))
            rows.append(self.np.asarray(self.shards[shard_index][offset:offset + self.seq], dtype=self.np.int64))
        return torch.from_numpy(self.np.stack(rows))


def build_model(cfg):
    from transformers import LlamaConfig, LlamaForCausalLM
    config = LlamaConfig(vocab_size=cfg["vocab_size"], max_position_embeddings=cfg["seq"],
                         tie_word_embeddings=True, use_cache=False, **SHAPES[cfg["shape"]])
    return LlamaForCausalLM(config)


def identity(cfg, ignore=()):
    return {k: v for k, v in cfg.items() if k not in NON_IDENTITY_KEYS and k not in ignore}


@__import__("functools").lru_cache(maxsize=None)
def _eval_stream(folder, vocab_size, seq):
    return TokenStream(folder, vocab_size, seq, seed=10_007)


EVAL_ROWS = 8  # rows per eval forward: the fp32 logits of 32 x 1024 x 49,152 (6 GB) OOM'd a 24 GB 4090 mid-training


def _chunked_loss(model, ids, use_amp):
    """Mean token loss of a batch, computed EVAL_ROWS rows at a time (equal-size chunks: same mean, less memory)."""
    import torch
    losses, rows = [], ids.shape[0]
    for start in range(0, rows, EVAL_ROWS):
        part = ids[start:start + EVAL_ROWS]
        with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            losses.append((float(model(input_ids=part, labels=part).loss.float()), part.shape[0]))
    return sum(l * n for l, n in losses) / rows


def evaluate(model, cfg, device, use_amp):
    """Mean loss on fixed batches of each eval set (same batches for every arm), EVAL_ROWS rows per forward."""
    import torch
    results = {}
    was_training = model.training
    model.eval()
    with torch.no_grad():
        for name, folder in sorted((cfg.get("eval_dirs") or {}).items()):
            stream = _eval_stream(str(folder), cfg["vocab_size"], cfg["seq"])
            total = 0.0
            for index in range(cfg["eval_batches"]):
                ids = stream.batch(index, cfg["micro_batch"]).to(device)
                total += _chunked_loss(model, ids, use_amp)
            results[name] = total / cfg["eval_batches"]
    model.train(was_training)
    return results


def full_eval_windows(folder, seq):
    """Every non-overlapping seq-token window of every shard in a folder, in file order."""
    import numpy as np
    windows = []
    for path in sorted(Path(folder).rglob("*.bin")):
        shard = np.memmap(path, dtype=np.uint16, mode="r")
        for start in range(0, len(shard) - seq + 1, seq):
            windows.append((shard, start))
    return windows


def evaluate_full(model, cfg, device, use_amp, max_batches=None):
    """Token-weighted mean loss over the whole of each eval set (brief §4.2 G1 numbers).

    Periodic evals use a few fixed random batches; this pass reads each eval set
    once, front to back, so the G1 gate is decided on all 20M (or 5M) held-out
    tokens. max_batches (config final_eval_batches) caps it for tests.
    """
    import numpy as np
    import torch
    results = {}
    was_training = model.training
    model.eval()
    with torch.no_grad():
        for name, folder in sorted((cfg.get("eval_dirs") or {}).items()):
            windows = full_eval_windows(folder, cfg["seq"])
            batch = cfg["micro_batch"]
            n_batches = (len(windows) + batch - 1) // batch
            if max_batches is not None:
                n_batches = min(n_batches, max_batches)
            loss_sum, tokens = 0.0, 0
            for b in range(n_batches):
                rows = [np.asarray(sh[st:st + cfg["seq"]], dtype=np.int64) for sh, st in windows[b * batch:(b + 1) * batch]]
                ids = torch.from_numpy(np.stack(rows)).to(device)
                loss = _chunked_loss(model, ids, use_amp)  # every row has seq-1 targets, so the row mean is exact
                predicted = ids.shape[0] * (ids.shape[1] - 1)  # labels are shifted by one inside the model
                loss_sum += loss * predicted
                tokens += predicted
            results[name] = loss_sum / tokens if tokens else None
            results[f"{name}_tokens"] = tokens
            results[f"{name}_batches"] = n_batches
    model.train(was_training)
    return results


def progress_line(step, tokens, total_tokens, loss_ema, loss, lr, grad_norm, tok_per_s, mem_gb, nonfinite, now=None):
    """One timestamped stdout line (every --log_every steps); tok_per_s is over the last log_every steps."""
    now = time.time() if now is None else now
    stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now))
    eta_min = (total_tokens - tokens) / tok_per_s / 60 if tok_per_s > 0 else float("inf")
    return (f"[{stamp}] step={step} tokens={tokens / 1e9:.4f}B loss_ema={loss_ema:.4f} loss={loss:.4f} "
            f"lr={lr:.3e} grad_norm={grad_norm:.3f} tok_s={tok_per_s:,.0f} mem_gb={mem_gb:.1f} "
            f"nonfinite={nonfinite} eta_min={eta_min:.1f}")


def save_snapshot(out, model, tokens):
    import torch
    folder = out / "snapshots"
    folder.mkdir(exist_ok=True)
    torch.save({k: v.detach().to("cpu", torch.float16) for k, v in model.state_dict().items()},
               folder / f"tokens_{tokens:012d}.pt")


def find_checkpoint(folders):
    """Newest checkpoint by step among ckpt.pt files under the given folders."""
    import torch
    best = None
    for folder in folders:
        for path in Path(folder).rglob("ckpt.pt"):
            meta = path.with_name("ckpt.json")
            step = json.loads(meta.read_text())["step"] if meta.exists() else \
                torch.load(path, map_location="cpu", weights_only=False)["step"]
            if best is None or step > best[0]:
                best = (step, path)
    return best[1] if best else None


def save_checkpoint(out, model, opt, scaler, state, cfg):
    import torch
    tmp = out / "ckpt.pt.tmp"
    torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                "scaler": scaler.state_dict() if scaler else None,
                "config": cfg, **state}, tmp)
    os.replace(tmp, out / "ckpt.pt")
    (out / "ckpt.json").write_text(json.dumps({**state, "config": cfg}, indent=2) + "\n")


def train(cfg, out, resume_from=(), max_minutes=660.0, max_steps_this_segment=None,
          ckpt_minutes=15.0, device=None, init_from=(), log_every=20):
    """Train until cfg's token budget, the time limit or the step limit.

    resume_from: continue this same run from its newest checkpoint (any config
    difference except total_tokens is refused). init_from: start a branch from
    a stable checkpoint; only SCHEDULE_KEYS may differ. resume_from wins when
    both find a checkpoint, so a branch's later segments resume normally.
    SIGTERM ends the segment cleanly after the current step (checkpoint and
    segment.json are written, finished=False); train/runpod_chain.py uses it to
    stop a run that has already failed a pre-registered stability clause.
    log_every: print progress_line() every that many steps (0 = never); the
    loss EMA (0.98) starts again at each segment's first step.
    """
    import torch
    started = time.monotonic()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    # One trainer per folder: held until this process exits (train/runpod_chain.py waits on it; Phase 1.5, 2026-12-29).
    lock_file = (out / "train.lock").open("a")
    try:
        fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit(f"Another trainer is already writing {out}")
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.startswith("cuda")
    torch.manual_seed(cfg["seed"])
    model = build_model(cfg).to(device).train()
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        (decay if param.dim() >= 2 else no_decay).append(param)
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": cfg["weight_decay"]},
                             {"params": no_decay, "weight_decay": 0.0}],
                            lr=cfg["peak_lr"], betas=(0.9, 0.95),
                            fused=bool(cfg.get("fused_adamw")) and use_amp)
    scaler = torch.amp.GradScaler("cuda") if use_amp else None
    state = {"step": 0, "tokens": 0, "nonfinite": 0, "segments": 0}
    resumed_from, branched_from = None, None
    cfg = {**cfg, "data_id": data_id(cfg.get("data_dir"))} if "data_id" not in cfg else cfg
    parent = find_checkpoint(resume_from)
    allowed = ("total_tokens",)
    if parent is None:
        parent = find_checkpoint(init_from)
        allowed = SCHEDULE_KEYS
        branched_from = str(parent) if parent is not None else None
    if parent is not None:
        ckpt = torch.load(parent, map_location=device, weights_only=False)
        theirs = identity({"data_id": None, **ckpt["config"]}, allowed)
        ours = identity(cfg, allowed)
        if theirs != ours:
            diff = sorted(k for k in set(theirs) | set(ours) if theirs.get(k) != ours.get(k))
            raise SystemExit(f"Parent checkpoint was trained with a different config: {diff}")
        model.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["opt"])
        # load_state_dict restores each group's "fused" flag from the checkpoint; set it for *this* device, so a state
        # saved on a CPU (e.g. the Track S conversion kernel) resumes with fused AdamW + GradScaler on CUDA and back.
        for group in opt.param_groups:
            group["fused"] = bool(cfg.get("fused_adamw")) and use_amp
        if scaler and ckpt["scaler"]:
            scaler.load_state_dict(ckpt["scaler"])
        state = {k: ckpt[k] for k in state}
        if branched_from is None:
            resumed_from = state["step"]
        else:
            state["segments"] = 0
            if state["tokens"] >= cfg["total_tokens"]:
                raise SystemExit("Branch budget ends before the stable checkpoint")
        parent_log = parent.with_name("train_log.csv")
        if parent_log.exists() and parent_log.resolve() != (out / "train_log.csv").resolve():
            shutil.copy(parent_log, out / "train_log.csv")
    state["segments"] += 1
    # A fresh start or a fresh branch: rows left by an earlier attempt that never checkpointed are not this run's
    # (Phase 1.5, 2026-12-29: they fooled the stability watch). A branch's train_log.csv was just replaced by its
    # parent's (above), so only its eval.jsonl is moved aside (seed 4's C, evicted before its first checkpoint).
    stale = ("train_log.csv", "eval.jsonl") if parent is None else ("eval.jsonl",) if branched_from is not None else ()
    if stale:
        for name in stale:
            old = out / name
            if old.exists():
                k = 1
                while (out / f"{old.stem}.discarded-{k}{old.suffix}").exists():
                    k += 1
                old.rename(out / f"{old.stem}.discarded-{k}{old.suffix}")
    for name in ("train_log.csv", "eval.jsonl"):  # an unclean shutdown can leave NUL padding where the last rows were
        log = out / name  # (Phase 1.5, 2026-12-29: the A100's 14:05 eviction; the next row was appended after it)
        if log.exists() and b"\x00" in (raw := log.read_bytes()):
            log.write_bytes(raw.replace(b"\x00", b""))
    # The compiled module shares parameters with ``model``; checkpoints and eval use ``model``.
    forward = torch.compile(model) if cfg.get("compile") and use_amp else model
    (out / "config.json").write_text(json.dumps({**cfg, "branched_from": branched_from}, indent=2) + "\n")
    eval_every = cfg.get("eval_every_tokens") or 0
    next_eval = (state["tokens"] // eval_every + 1) * eval_every if eval_every else None
    snapshots = sorted(t for t in (cfg.get("snapshot_tokens") or []) if t > state["tokens"])
    eval_log = (out / "eval.jsonl").open("a")
    if cfg.get("eval_dirs") and branched_from is not None or (cfg.get("eval_dirs") and state["step"] == 0):
        eval_log.write(json.dumps({"step": state["step"], "tokens": state["tokens"],
                                   **evaluate(model, cfg, device, use_amp)}) + "\n")
        eval_log.flush()
    stream = TokenStream(cfg.get("data_dir"), cfg["vocab_size"], cfg["seq"], cfg["seed"])
    tokens_per_step = cfg["micro_batch"] * cfg["accum"] * cfg["seq"]
    log_path = out / "train_log.csv"
    new_log = not log_path.exists()
    log_file = log_path.open("a", newline="")
    writer = csv.DictWriter(log_file, fieldnames=LOG_FIELDS)
    if new_log:
        writer.writeheader()
    last_ckpt = time.monotonic()
    steps_here, last_loss, loss_ema = 0, None, None
    window_start, window_tokens = time.monotonic(), 0
    stop = {"signal": None}
    previous_handler = signal.signal(signal.SIGTERM, lambda signum, frame: stop.update(signal=signum)) \
        if __import__("threading").current_thread() is __import__("threading").main_thread() else None
    while state["tokens"] < cfg["total_tokens"]:
        if stop["signal"] is not None:
            break
        if (time.monotonic() - started) / 60 >= max_minutes:
            break
        if max_steps_this_segment is not None and steps_here >= max_steps_this_segment:
            break
        step_start = time.monotonic()
        lr = lr_at(state["tokens"], cfg)
        for group in opt.param_groups:
            group["lr"] = lr
        opt.zero_grad(set_to_none=True)
        total = 0.0
        for micro in range(cfg["accum"]):
            ids = stream.batch(state["step"] * cfg["accum"] + micro, cfg["micro_batch"]).to(device)
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                loss = forward(input_ids=ids, labels=ids).loss / cfg["accum"]
            (scaler.scale(loss) if scaler else loss).backward()
            total += float(loss.detach())
        if scaler:
            scaler.unscale_(opt)
        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"]))
        if not math.isfinite(total) or not math.isfinite(grad_norm):
            state["nonfinite"] += 1
        if scaler:
            scaler.step(opt)
            scaler.update()
        else:
            opt.step()
        state["step"] += 1
        state["tokens"] += tokens_per_step
        steps_here += 1
        last_loss = total
        if use_amp:
            torch.cuda.synchronize()
        mem_gb = torch.cuda.max_memory_allocated() / 1e9 if use_amp else 0.0
        writer.writerow({"step": state["step"], "tokens": state["tokens"], "lr": lr, "loss": total,
                         "grad_norm": grad_norm,
                         "tok_per_s": tokens_per_step / (time.monotonic() - step_start),
                         "mem_gb": mem_gb, "nonfinite": state["nonfinite"], "time": round(time.time(), 3)})
        log_file.flush()
        if math.isfinite(total):
            loss_ema = total if loss_ema is None else 0.98 * loss_ema + 0.02 * total
        window_tokens += tokens_per_step
        if log_every and steps_here % log_every == 0:
            rate = window_tokens / max(time.monotonic() - window_start, 1e-9)
            print(progress_line(state["step"], state["tokens"], cfg["total_tokens"],
                                loss_ema if loss_ema is not None else float("nan"), total, lr, grad_norm,
                                rate, mem_gb, state["nonfinite"]), flush=True)
            window_start, window_tokens = time.monotonic(), 0
        while snapshots and state["tokens"] >= snapshots[0]:
            save_snapshot(out, model, snapshots.pop(0))
        if next_eval is not None and state["tokens"] >= next_eval:
            eval_log.write(json.dumps({"step": state["step"], "tokens": state["tokens"], "lr": lr,
                                       **evaluate(model, cfg, device, use_amp)}) + "\n")
            eval_log.flush()
            next_eval += eval_every
        if (time.monotonic() - last_ckpt) / 60 >= ckpt_minutes:
            save_checkpoint(out, model, opt, scaler, state, cfg)
            last_ckpt = time.monotonic()
    log_file.close()
    if previous_handler is not None:
        signal.signal(signal.SIGTERM, previous_handler)
    finished = state["tokens"] >= cfg["total_tokens"]
    if finished and cfg.get("eval_dirs"):
        eval_log.write(json.dumps({"step": state["step"], "tokens": state["tokens"], "final": True, "full": True,
                                   **evaluate_full(model, cfg, device, use_amp,
                                                   cfg.get("final_eval_batches"))}) + "\n")
    eval_log.close()
    save_checkpoint(out, model, opt, scaler, state, cfg)
    summary = {**state, "resumed_from_step": resumed_from, "branched_from": branched_from,
               "steps_this_segment": steps_here,
               "last_loss": last_loss, "finished": state["tokens"] >= cfg["total_tokens"],
               "seconds": time.monotonic() - started, "device": device,
               "stopped_by_signal": stop["signal"]}
    (out / "segment.json").write_text(json.dumps(summary, indent=2) + "\n")
    lock_file.close()
    return summary


def default_config(**overrides):
    cfg = dict(shape="nano_50m", vocab_size=49152, seq=1024, seed=0, micro_batch=8, accum=16,
               peak_lr=1e-3, warmup_tokens=0, total_tokens=0, decay_start_tokens=None,
               decay_shape="linear", decay_floor=0.0, weight_decay=0.1, grad_clip=1.0,
               data_dir=None, eval_dirs=None, eval_every_tokens=0, eval_batches=20, final_eval_batches=None,
               snapshot_tokens=None, fused_adamw=False, compile=False)
    unknown = set(overrides) - set(cfg)
    if unknown:
        raise SystemExit(f"Unknown config keys: {sorted(unknown)}")
    cfg.update(overrides)
    return cfg


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True, help="JSON file with default_config overrides")
    p.add_argument("--out", required=True)
    p.add_argument("--resume_from", nargs="*", default=[])
    p.add_argument("--init_from", nargs="*", default=[])
    p.add_argument("--max_minutes", type=float, default=660.0)
    p.add_argument("--max_steps_this_segment", type=int)
    p.add_argument("--ckpt_minutes", type=float, default=15.0)
    p.add_argument("--log_every", type=int, default=20, help="Progress line every N steps (0 = off)")
    args = p.parse_args()
    cfg = default_config(**json.loads(Path(args.config).read_text()))
    print(json.dumps(train(cfg, args.out, args.resume_from, args.max_minutes,
                           args.max_steps_this_segment, args.ckpt_minutes, init_from=args.init_from,
                           log_every=args.log_every)))


if __name__ == "__main__":
    main()
