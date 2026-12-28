"""KL(π ‖ π_0) of a trained model against its init, measured the same way for RL finals and SFT runs (Phase 1.5).

Definition (fixed in configs/phase15/PREREG.md, W1): the **exact per-token KL over the whole vocabulary**,
averaged over the token positions of π's own greedy completions of the first ``n_prompts`` (256) eval prompts:

    KL = (1 / T) Σ_{prompts} Σ_{t in completion} Σ_v π(v | ctx_t) [log π(v | ctx_t) − log π_0(v | ctx_t)]

with ctx_t = prompt + completion tokens before t, T the number of completion tokens. It is exact at each
position (no sampling estimator), so a greedy path is a valid place to evaluate it; it is not the k3 sample estimate
that rl.grpo logs on its rollouts (both are reported, labelled). fp32 log-softmax of fp16-autocast logits on CUDA.
"""


def completion_logp_all(model, prompts, completions, pad_id, use_amp):
    """log π(· | ctx) over the vocabulary at every completion position: [tokens, vocab] fp32, row order."""
    import torch
    device = next(model.parameters()).device
    width = max(len(p) + len(c) for p, c in zip(prompts, completions))
    ids = torch.full((len(prompts), width), pad_id, dtype=torch.long)
    mask = torch.zeros((len(prompts), width), dtype=torch.long)
    positions = []
    for r, (p, c) in enumerate(zip(prompts, completions)):
        row = list(p) + list(c)
        ids[r, :len(row)] = torch.tensor(row, dtype=torch.long)
        mask[r, :len(row)] = 1
        positions.extend(r * width + t for t in range(len(p) - 1, len(p) + len(c) - 1))
    positions = torch.tensor(positions, dtype=torch.long, device=device)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
        hidden = model.get_decoder()(input_ids=ids.to(device), attention_mask=mask.to(device)).last_hidden_state
        logits = model.get_output_embeddings()(hidden.reshape(-1, hidden.shape[-1])[positions])
    return torch.log_softmax(logits.float(), dim=-1)


def token_kl(policy, ref, prompts, completions, pad_id, use_amp, micro=8):
    """(mean exact KL(π ‖ π_0) per completion token, number of tokens). Empty completions are skipped."""
    total, tokens = 0.0, 0
    pairs = [(p, c) for p, c in zip(prompts, completions) if len(c)]
    for s in range(0, len(pairs), micro):
        chunk = pairs[s:s + micro]
        ps, cs = [p for p, _ in chunk], [c for _, c in chunk]
        lp = completion_logp_all(policy, ps, cs, pad_id, use_amp)
        lq = completion_logp_all(ref, ps, cs, pad_id, use_amp)
        total += float((lp.exp() * (lp - lq)).sum(-1).double().sum())
        tokens += lp.shape[0]
    return (total / tokens if tokens else None), tokens


def greedy_kl(policy, ref, generator, prompt_ids, max_new_tokens, pad_id, use_amp, micro=8):
    """KL along π's greedy completions (``generator`` generates from ``policy``)."""
    completions = [row[0] for row in generator.generate(prompt_ids, 1, 0.0, max_new_tokens, seed=0)]
    kl, tokens = token_kl(policy, ref, prompt_ids, completions, pad_id, use_amp, micro)
    return {"kl_exact": kl, "kl_tokens": tokens, "kl_prompts": len(prompt_ids),
            "kl_method": "exact per-token KL(pi || pi_0) over the vocabulary along pi's greedy completions"}
