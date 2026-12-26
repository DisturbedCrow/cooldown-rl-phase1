"""The policy model for RL: loading, EOS/pad wiring, and per-token log-probabilities.

The model is held in fp32 (master weights) and run under fp16 autocast on CUDA
(the T4 has no bf16). Log-probabilities are computed from fp32 logits.
"""
import hashlib
from pathlib import Path


def load_policy(init, revision=None, device="cpu", tokenizer=None):
    """(model fp32, tokenizer, eos_id, pad_id) for any form ``train.load.load_model`` accepts.

    The model's config and generation config get the tokenizer's EOS/pad ids:
    Track N models are built from a bare LlamaConfig whose default eos (2) is
    not the SmolLM2 tokenizer's (0), and pretraining separated documents with
    the tokenizer's EOS (data/build.py).
    """
    import torch
    from train.load import load_model, load_tokenizer
    model, _ = load_model(init, device=device, dtype=torch.float32, revision=revision)
    tokenizer = tokenizer if tokenizer is not None else load_tokenizer()
    eos_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos_id
    for conf in (model.config, model.generation_config):
        conf.eos_token_id, conf.pad_token_id = eos_id, pad_id
    model.train()
    return model, tokenizer, eos_id, pad_id


def encode(tokenizer, text):
    return list(tokenizer(text, add_special_tokens=False)["input_ids"])


def max_positions(model):
    return getattr(model.config, "max_position_embeddings", None)


def hf_source(init, revision, model, tokenizer, folder):
    """(path or hub id, revision) of θ_0 as a Hugging Face model vLLM can load.

    An HF directory or hub id is used as is; a Track N ``ckpt.pt``/snapshot is
    written once with ``save_pretrained`` into ``folder``.
    """
    p = Path(str(init))
    if (p.is_dir() and (p / "config.json").exists() and not (p / "ckpt.pt").exists()) or not p.exists():
        return str(init), revision
    folder = Path(folder)
    if not (folder / "config.json").exists():
        model.save_pretrained(folder)
        if hasattr(tokenizer, "save_pretrained"):
            tokenizer.save_pretrained(folder)
    return str(folder), None


def state_sha256(model):
    """Short hash of the weights, recorded in the run config (which θ_0 a run started from)."""
    h = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        h.update(name.encode())
        h.update(tensor.detach().float().cpu().numpy().tobytes())
    return h.hexdigest()[:16]


def completion_logprobs(model, prompts, completions, pad_id, use_amp, entropy=False):
    """log π(c_t | prompt, c_<t) for every completion token, flat in row order; optionally the entropies.

    Rows are prompt + completion, right-padded (so position ids are the plain
    0..L-1 the generators also use and no query row is fully masked). The LM
    head runs only on the hidden states that predict completion tokens, so the
    fp32 logits are (completion tokens × vocab), not (all tokens × vocab).
    Entropy is the full-distribution token entropy -Σ p log p at T = 1, under
    no_grad (a metric, not part of the loss).
    """
    import torch
    device = next(model.parameters()).device
    width = max(len(p) + len(c) for p, c in zip(prompts, completions))
    ids = torch.full((len(prompts), width), pad_id, dtype=torch.long)
    mask = torch.zeros((len(prompts), width), dtype=torch.long)
    positions, targets = [], []
    for r, (p, c) in enumerate(zip(prompts, completions)):
        row = list(p) + list(c)
        ids[r, :len(row)] = torch.tensor(row, dtype=torch.long)
        mask[r, :len(row)] = 1
        positions.extend(r * width + t for t in range(len(p) - 1, len(p) + len(c) - 1))
        targets.extend(c)
    positions = torch.tensor(positions, dtype=torch.long, device=device)
    targets = torch.tensor(targets, dtype=torch.long, device=device)
    with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
        hidden = model.get_decoder()(input_ids=ids.to(device), attention_mask=mask.to(device)).last_hidden_state
        logits = model.get_output_embeddings()(hidden.reshape(-1, hidden.shape[-1])[positions])
    logp_all = torch.log_softmax(logits.float(), dim=-1)
    logp = logp_all.gather(1, targets[:, None]).squeeze(1)
    ent = None
    if entropy:
        with torch.no_grad():
            ent = -(logp_all.exp() * logp_all).sum(-1)
    return logp, ent
