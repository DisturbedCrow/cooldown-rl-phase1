"""PREREG R13: symmetric per-output-channel absmax int4 on every linear weight matrix (attention and MLP); embeddings and
norms in fp16; no calibration data; one procedure for every model.

    scale_r = max_j |W_rj| / 7  (a zero row keeps scale 1);  q = clamp(round(W / scale_r), -7, 7)  (torch.round: half to
    even);  W_hat = q * scale_r computed in fp32, stored in fp16.

The LM head is skipped when it is tied to the input embedding (then it *is* the embedding, kept fp16). Every other
tensor is cast to fp16. ``fp16_copy`` is the baseline: the same model in fp16 with no quantisation.
"""
import copy

LEVELS = 7


def quantize_weight(w):
    """(W_hat fp16, q int8, scale fp32) for one 2-D weight (rows = output channels)."""
    import torch
    w32 = w.detach().float()
    absmax = w32.abs().amax(dim=1, keepdim=True)
    scale = torch.where(absmax > 0, absmax / LEVELS, torch.ones_like(absmax))
    q = torch.clamp(torch.round(w32 / scale), -LEVELS, LEVELS)
    return (q * scale).to(torch.float16), q.to(torch.int8), scale.squeeze(1)


def tied_head(model):
    head, emb = model.get_output_embeddings(), model.get_input_embeddings()
    return head is not None and emb is not None and head.weight.data_ptr() == emb.weight.data_ptr()


def fp16_copy(model):
    import torch
    m = copy.deepcopy(model).to(torch.float16)
    return m


def quantized_copy(model):
    """(fp16 model with every nn.Linear weight on the int4 grid, report)."""
    import torch
    m = fp16_copy(model)
    skip = {id(m.get_output_embeddings())} if tied_head(m) else set()
    done, skipped = [], []
    for name, mod in m.named_modules():
        if isinstance(mod, torch.nn.Linear):
            if id(mod) in skip:
                skipped.append(name)
                continue
            src = dict(model.named_modules())[name].weight  # quantise from the original precision, not the fp16 copy
            w_hat, _, _ = quantize_weight(src)
            with torch.no_grad():
                mod.weight.copy_(w_hat)
            done.append(name)
    return m, {"quantized": done, "skipped_tied_head": skipped, "levels": 2 * LEVELS + 1,
               "rule": "symmetric per-output-channel absmax int4, scale = absmax/7, round half to even, fp16 storage"}
