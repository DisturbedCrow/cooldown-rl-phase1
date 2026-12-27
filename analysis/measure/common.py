"""Shared definitions: the fixed loss sets and the one loss function every measure uses.

Loss
----
Every loss in ``analysis.measure`` is the token-weighted mean next-token cross-entropy
(natural log, nats per token) over the *target positions* of a fixed loss set:

    L(theta) = (1 / N) * sum_{batches} sum_{(row, t) : target[row, t] != -100}
               -log softmax(f_theta(input[row, :t+1]))[target[row, t]]

computed in fp32 (the model is loaded in fp32, no autocast), with PyTorch's math SDPA
backend (the only backend with a double backward, needed by the curvature measures;
used for every forward so all measures share one numerical path), ``use_cache=False``.
``N`` is the number of target positions in the whole set, so splitting a batch into
micro-batches (``micro`` rows at a time) changes nothing but memory.

Loss sets
---------
``val_mix`` (pretraining loss; brief §8 "8 batches x 16 seqs"): ``n_batches`` batches
of ``batch_size`` rows of ``seq`` tokens drawn by ``train.pretrain.TokenStream`` from the
uint16 ``*.bin`` shards of the eval folder with seed ``VAL_SEED`` (=4242), batch ``k``
being ``TokenStream(eval_dir, vocab, seq, seed=4242).batch(k, batch_size)``: each row
picks a shard with probability proportional to its size and a uniformly random offset.
Targets are the next tokens, so a row of ``seq`` tokens has ``seq - 1`` targets.
Defaults 8 x 16 x 1024 give 131,072 input tokens and N = 130,944 targets. The batches
depend only on (eval folder, seed, sizes), so every arm is measured on the same tokens;
``tokens_sha256`` in the JSON proves it.

``tasks`` (RL-task loss; brief §8 "also on the RL-task loss"): the first
``n_examples`` (default 512) examples of ``tasks.gen.stream(task_seed=0, "test")``
(held-out test split; by default every kind at the pretraining size distribution
``tasks.gen.PRETRAIN_SIZES``), each encoded exactly as in pretraining
(``data/build.py``: ``tokenize(text, add_special_tokens=False) + [EOS]``, no BOS). The
targets are the solution tokens: every token after the prompt ``Q: <question>\\nA:``
including the final EOS (stopping is part of the task). Prompt tokens and padding are
not targets. Examples are sorted by length (ties by stream order) and cut into batches
of ``batch_size`` (default 32), right-padded with EOS; with a causal model right padding
does not change any real position. Examples longer than ``max_len`` (default: the
model's ``seq``) are dropped and counted.

JSON keys of a loss-set description (``LossSet.describe``): ``name``, ``n_batches``,
``rows``, ``n_input_tokens``, ``n_targets``, ``tokens_sha256`` and the parameters that
built it (``source``, ``seed``, ``seq`` / task settings).
"""
import hashlib
import json
import math
import os
from pathlib import Path

VAL_SEED = 4242
DENSITY_THRESHOLD = math.log(10 / 9)  # see density.py


class ByteTokenizer:
    """TEST ONLY: one token per UTF-8 byte, EOS = 0 (fits the ``tiny`` shape's vocab of 256)."""
    name = "bytes"
    eos_token_id = 0

    def encode(self, text):
        return list(text.encode("utf-8"))

    def decode(self, ids, skip_special_tokens=True):
        return bytes(i for i in ids if 0 < i < 256 or not skip_special_tokens).decode("utf-8", errors="replace")


class HFTokenizer:
    """The pinned SmolLM2 tokenizer used by data/build.py, with its encoding call."""

    def __init__(self, tokenizer, name):
        self.tokenizer, self.name, self.eos_token_id = tokenizer, name, tokenizer.eos_token_id

    def encode(self, text):
        return self.tokenizer(text, add_special_tokens=False)["input_ids"]

    def decode(self, ids, skip_special_tokens=True):
        return self.tokenizer.decode(ids, skip_special_tokens=skip_special_tokens)


def get_tokenizer(kind):
    if kind == "bytes":
        return ByteTokenizer()
    if kind == "smollm2":
        from train.load import TOKENIZER, load_tokenizer
        return HFTokenizer(load_tokenizer(), f"{TOKENIZER[0]}@{TOKENIZER[1]}")
    raise SystemExit(f"Unknown tokenizer {kind}")


class LossSet:
    """Fixed batches: a list of (input_ids, targets) int64 CPU tensors; targets are -100 where ignored."""

    def __init__(self, name, batches, info):
        self.name, self.batches, self.info = name, batches, info
        self.n_targets = int(sum(int((t != -100).sum()) for _, t in batches))

    def describe(self):
        h = hashlib.sha256()
        for ids, targets in self.batches:
            h.update(ids.numpy().tobytes())
            h.update(targets.numpy().tobytes())
        return {"name": self.name, "n_batches": len(self.batches), "rows": int(sum(i.shape[0] for i, _ in self.batches)),
                "n_input_tokens": int(sum(i.numel() for i, _ in self.batches)), "n_targets": self.n_targets,
                "tokens_sha256": h.hexdigest(), **self.info}


def val_loss_set(eval_dir, n_batches, batch_size, seq, vocab_size, seed=VAL_SEED, name="val_mix"):
    import torch
    from train.pretrain import TokenStream
    stream = TokenStream(str(eval_dir), vocab_size, seq, seed)
    batches = []
    for k in range(n_batches):
        ids = stream.batch(k, batch_size)
        if int(ids.max()) >= vocab_size:
            raise SystemExit(f"{eval_dir} has token ids >= the model vocab {vocab_size}")
        targets = torch.cat([ids[:, 1:], torch.full((ids.shape[0], 1), -100, dtype=ids.dtype)], dim=1)
        batches.append((ids, targets))
    return LossSet(name, batches, {"source": str(eval_dir), "seed": seed, "seq": seq, "batch_size": batch_size})


def task_examples(tokenizer, n, seed=0, kinds=None, sizes=None, max_len=1024, max_draws=None, marker="####"):
    """First n test-split examples that fit in max_len tokens, encoded as in pretraining.

    Returns (examples, info). Each example: kind, size, ids (prompt + solution + EOS),
    n_prompt (number of prompt tokens), index (position in the stream). Refuses to
    return fewer than n examples (after max_draws stream items, default 50 n + 100).
    """
    from tasks import gen
    kinds = tuple(kinds or gen.KINDS)
    sizes = {k: list(v) for k, v in (sizes or gen.PRETRAIN_SIZES).items()}
    eos = tokenizer.eos_token_id
    examples, skipped, fallbacks = [], 0, 0
    max_draws = 50 * n + 100 if max_draws is None else max_draws
    for index, ex in enumerate(gen.stream(seed, "test", kinds=kinds, sizes=sizes, marker=marker)):
        if len(examples) >= n or index >= max_draws:
            break
        full, prompt = tokenizer.encode(ex["text"]), tokenizer.encode(ex["prompt"])
        if full[:len(prompt)] != prompt:  # a token merged across the prompt boundary
            full = prompt + tokenizer.encode(ex["text"][len(ex["prompt"]):])
            fallbacks += 1
        ids = full + [eos]
        if len(ids) > max_len:
            skipped += 1
            continue
        examples.append({"kind": ex["kind"], "size": ex["size"], "ids": ids, "n_prompt": len(prompt), "index": index})
    if len(examples) < n:
        raise SystemExit(f"Only {len(examples)} of {n} task examples fit in {max_len} tokens ({skipped} too long)")
    info = {"split": "test", "task_seed": seed, "marker": marker, "kinds": list(kinds), "sizes": sizes, "max_len": max_len,
            "tokenizer": tokenizer.name, "skipped_too_long": skipped, "boundary_fallbacks": fallbacks,
            "n_examples": len(examples)}
    return examples, info


def batch_examples(examples, batch_size, pad_id):
    """Sort by length (ties by stream index), cut into batches, right-pad. Returns [(ids, targets, members)]."""
    import torch
    order = sorted(examples, key=lambda e: (len(e["ids"]), e["index"]))
    out = []
    for start in range(0, len(order), batch_size):
        members = order[start:start + batch_size]
        width = max(len(e["ids"]) for e in members)
        ids = torch.full((len(members), width), pad_id, dtype=torch.int64)
        targets = torch.full((len(members), width), -100, dtype=torch.int64)
        for row, e in enumerate(members):
            seq = torch.tensor(e["ids"], dtype=torch.int64)
            ids[row, :len(seq)] = seq
            # position t predicts token t+1; only solution tokens (t+1 >= n_prompt) are targets
            targets[row, e["n_prompt"] - 1:len(seq) - 1] = seq[e["n_prompt"]:]
        out.append((ids, targets, members))
    return out


def task_loss_set(examples, info, batch_size, pad_id, name="tasks"):
    batches = [(ids, targets) for ids, targets, _ in batch_examples(examples, batch_size, pad_id)]
    return LossSet(name, batches, {"source": "tasks.gen test split", "batch_size": batch_size, **info})


def forward_logits(model, ids):
    """fp32 logits [rows, T, V] with the math SDPA backend (supports double backward)."""
    from torch.nn.attention import SDPBackend, sdpa_kernel
    with sdpa_kernel([SDPBackend.MATH]):
        return model(input_ids=ids, use_cache=False).logits.float()


def summed_ce(model, ids, targets):
    import torch.nn.functional as F
    logits = forward_logits(model, ids)
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1),
                           ignore_index=-100, reduction="sum")


def micro_batches(loss_set, micro):
    for ids, targets in loss_set.batches:
        for start in range(0, ids.shape[0], micro):
            yield ids[start:start + micro], targets[start:start + micro]


def loss_terms(model, loss_set, device, micro):
    """Callable yielding the scalar pieces sum_CE(micro-batch) / N; their sum is L(theta)."""
    def terms():
        for ids, targets in micro_batches(loss_set, micro):
            yield summed_ce(model, ids.to(device), targets.to(device)) / loss_set.n_targets
    return terms


def mean_loss(model, loss_set, device, micro):
    """L(theta) as a Python float (no graph)."""
    import torch
    total = 0.0
    with torch.no_grad():
        for ids, targets in micro_batches(loss_set, micro):
            total += float(summed_ce(model, ids.to(device), targets.to(device)).double())
    return total / loss_set.n_targets


def params_of(model):
    """(names, tensors) of the trainable parameters; a tied LM head appears once (as the embedding)."""
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    return [n for n, _ in named], [p for _, p in named]


def weights_fingerprint(model):
    """sha256 over the fp32 bytes of every parameter in named_parameters order, and the L2 norm."""
    import torch
    h, sq = hashlib.sha256(), 0.0
    for name, p in model.named_parameters():
        t = p.detach().to("cpu", torch.float32).contiguous()
        h.update(name.encode())
        h.update(t.numpy().tobytes())
        sq += float(t.double().pow(2).sum())
    return h.hexdigest(), math.sqrt(sq)


def parse_hf(spec):
    """hf://<org>/<repo>[@<revision>]/<path> -> (repo, revision, path, is_dir); is_dir when path ends with / or is empty."""
    rest = spec[len("hf://"):]
    parts = rest.split("/")
    if len(parts) < 2 or not parts[0] or not parts[1]:
        raise SystemExit(f"Not an hf:// path: {spec}")
    name, _, revision = parts[1].partition("@")
    sub = "/".join(parts[2:])
    is_dir = sub == "" or sub.endswith("/")
    return f"{parts[0]}/{name}", revision or None, sub.rstrip("/"), is_dir


def _hf_token():
    """HF_TOKEN from the environment, else a Kaggle secret named HF_TOKEN if one is attached; never printed."""
    if os.environ.get("HF_TOKEN"):
        return os.environ["HF_TOKEN"]
    try:
        from kaggle_secrets import UserSecretsClient
        return UserSecretsClient().get_secret("HF_TOKEN")
    except Exception:
        return None


def resolve_path(spec, cache_dir=None):
    """Local paths pass through; hf:// paths are downloaded (files with hf_hub_download, folders with snapshot_download)."""
    if not str(spec).startswith("hf://"):
        return str(spec)
    from huggingface_hub import hf_hub_download, snapshot_download
    repo, revision, sub, is_dir = parse_hf(spec)
    token = _hf_token()
    if is_dir:
        root = snapshot_download(repo, revision=revision, cache_dir=cache_dir, token=token,
                                 allow_patterns=[f"{sub}/*"] if sub else None)
        return str(Path(root) / sub) if sub else str(root)
    local = hf_hub_download(repo, sub, revision=revision, cache_dir=cache_dir, token=token)
    parent = Path(sub).parent
    if parent.name == "snapshots":  # a weights-only snapshot needs its run's config.json (train/load.py)
        hf_hub_download(repo, str(parent.parent / "config.json"), revision=revision, cache_dir=cache_dir, token=token)
    return local


def find_dir(pattern):
    """A directory path, or a glob (``**`` allowed) that must match exactly one directory."""
    if not any(c in str(pattern) for c in "*?["):
        return str(pattern)
    import glob
    hits = sorted(p for p in glob.glob(str(pattern), recursive=True) if Path(p).is_dir())
    if len(hits) != 1:
        raise SystemExit(f"--eval_dir {pattern} matched {len(hits)} directories: {hits[:5]}")
    return hits[0]


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1) + "\n")
    os.replace(tmp, path)
