"""Stage 0 measured training throughput for the planned model shapes."""
import time


def run():
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM

    shapes = {
        "nano_50m": dict(hidden_size=640, intermediate_size=1728, num_hidden_layers=10,
                         num_attention_heads=10, num_key_value_heads=10),
        "smollm2_135m": dict(hidden_size=576, intermediate_size=1536, num_hidden_layers=30,
                             num_attention_heads=9, num_key_value_heads=3),
    }
    results = {}
    for name, shape in shapes.items():
        config = LlamaConfig(vocab_size=49152, max_position_embeddings=1024,
                             tie_word_embeddings=True, use_cache=False, **shape)
        model = LlamaForCausalLM(config).cuda().train()
        model.gradient_checkpointing_enable()
        params = sum(p.numel() for p in model.parameters())
        nonembedding = params - model.get_input_embeddings().weight.numel()
        if name == "nano_50m":
            assert 45_000_000 <= nonembedding <= 55_000_000, nonembedding
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
        scaler = torch.amp.GradScaler("cuda")
        batch, seq, steps = 2, 1024, 3
        ids = torch.randint(0, config.vocab_size, (batch, seq), device="cuda")
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        for step in range(steps + 1):
            if step == 1:
                torch.cuda.synchronize()
                start = time.monotonic()
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                loss = model(input_ids=ids, labels=ids).loss
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        torch.cuda.synchronize()
        seconds = time.monotonic() - start
        results[name] = {"params": params, "nonembedding_params": nonembedding,
                         "batch": batch, "seq": seq, "steps": steps,
                         "tokens_per_second": batch * seq * steps / seconds,
                         "peak_gb": torch.cuda.max_memory_allocated() / 1e9,
                         "seconds": seconds, "loss": float(loss.detach())}
        del model, opt, scaler, ids
        torch.cuda.empty_cache()
    return results
