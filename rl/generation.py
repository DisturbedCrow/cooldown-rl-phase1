"""One generation interface for RL rollouts, evaluation and calibration; two backends.

    gen = make_generator("hf" | "vllm", model, cfg, eos_id, pad_id, source=..., revision=...)
    gen.generate(prompt_ids, n, temperature, max_new_tokens, seed)  # -> per prompt, n lists of token ids
    gen.sync(model)                                                 # after every optimizer step
    gen.close()

A completion is a list of token ids that ends with EOS when the model stopped
(EOS kept, so its log-probability is trained) and is otherwise exactly
``max_new_tokens`` long. ``temperature`` 0 means greedy (n must be 1). At
temperature > 0 sampling is from the full distribution (no top-k, no top-p),
so rollouts are samples of π_t: GRPO is on-policy and the KL(π_t‖π_0) estimate
in ``rl.grpo`` is valid. Generation stops only at EOS or at max_new_tokens; no
stop strings, so a model that keeps writing after its answer is scored on the
last ``####`` field it wrote (``tasks.verify``).

Backends
--------
``hf``   batched ``model.generate`` on the live training model, left-padded, in
         chunks of ``gen_batch`` sequences, fp16 autocast on CUDA. ``sync`` has
         nothing to copy.
``vllm`` a vLLM engine colocated on the training GPU (fp16, eager, prefix caching
         off), in-process (``VLLM_ENABLE_V1_MULTIPROCESSING=0``) so weights can be
         loaded into it directly; ``sync`` copies the policy's state dict into the
         engine's model after every optimizer step. vLLM is imported only here,
         and must be installed before the process first imports torch
         (STAGE0_REPORT: ``pip install vllm`` swaps torch on disk).
         **The vllm backend, including its weight sync, is untested until the T4
         smoke** (``rl.smoke``); the smoke's ``sync_err`` columns compare the
         engine's log-probabilities with the policy's after each sync.

**Use the same backend for every arm in a comparison.** The backends do not
produce identical samples (different kernels, fp16 rounding, RNG streams), so
switching backend between arms would be an arm difference (brief §1 rule 2).
Each run records its backend in config.json and a resumed run refuses another.
"""
import hashlib
import os


def seed_of(*parts):
    """A 60-bit integer seed from any parts, stable across processes and Python versions."""
    return int(hashlib.sha256("-".join(str(p) for p in parts).encode()).hexdigest()[:15], 16)


def cut_at_eos(ids, eos_id):
    """Completion up to and including the first EOS."""
    return ids[:ids.index(eos_id) + 1] if eos_id in ids else ids


class HFGenerator:
    """Batched Hugging Face ``generate`` on the live training model."""

    name = "hf"
    shares_weights = True  # generates from the training model itself

    def __init__(self, model, eos_id, pad_id, batch=128, use_amp=False):
        self.model, self.eos_id, self.pad_id, self.batch, self.use_amp = model, eos_id, pad_id, batch, use_amp

    def sync(self, model):
        self.model = model

    def close(self):
        pass

    def generate(self, prompt_ids, n, temperature, max_new_tokens, seed):
        import torch
        if temperature == 0 and n != 1:
            raise ValueError("greedy decoding gives one completion per prompt")
        rows = [(i, list(p)) for i, p in enumerate(prompt_ids) for _ in range(n)]
        out = [[] for _ in prompt_ids]
        device = next(self.model.parameters()).device
        was_training = self.model.training
        self.model.eval()
        if temperature > 0:
            sample = dict(do_sample=True, temperature=float(temperature), top_k=0, top_p=1.0)
        else:
            sample = dict(do_sample=False)
        try:
            for chunk_index, start in enumerate(range(0, len(rows), self.batch)):
                chunk = rows[start:start + self.batch]
                width = max(len(p) for _, p in chunk)
                ids = torch.full((len(chunk), width), self.pad_id, dtype=torch.long)
                mask = torch.zeros((len(chunk), width), dtype=torch.long)
                for r, (_, p) in enumerate(chunk):
                    ids[r, width - len(p):] = torch.tensor(p, dtype=torch.long)
                    mask[r, width - len(p):] = 1
                if temperature > 0:
                    torch.manual_seed(seed_of(seed, chunk_index))
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=self.use_amp):
                    gen = self.model.generate(input_ids=ids.to(device), attention_mask=mask.to(device),
                                              max_new_tokens=max_new_tokens, eos_token_id=self.eos_id,
                                              pad_token_id=self.pad_id, use_cache=True, num_beams=1, **sample)
                for r, (i, _) in enumerate(chunk):
                    out[i].append(cut_at_eos(gen[r, width:].tolist(), self.eos_id))
        finally:
            self.model.train(was_training)
        return out


def _construct(factory, kwargs):
    """Call factory(**kwargs), dropping keyword arguments this library version rejects; returns (obj, dropped)."""
    dropped = []
    while True:
        try:
            return factory(**kwargs), dropped
        except TypeError as exc:
            bad = [k for k in kwargs if f"'{k}'" in str(exc)]
            if not bad:
                raise
            dropped.append(bad[0])
            kwargs = {k: v for k, v in kwargs.items() if k != bad[0]}


class VLLMGenerator:
    """vLLM engine on the training GPU, weights synced from the policy. Untested until the T4 smoke."""

    name = "vllm"
    shares_weights = False

    def __init__(self, source, revision, tokenizer_source, tokenizer_revision, eos_id, cfg):
        # In-process engine: the weight sync below reaches the engine's model directly.
        os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
        import vllm
        from vllm import LLM
        self.eos_id, self.version = eos_id, vllm.__version__
        kwargs = dict(model=str(source), revision=revision, tokenizer=tokenizer_source,
                      tokenizer_revision=tokenizer_revision, dtype="float16",
                      gpu_memory_utilization=cfg["vllm_gpu_memory_utilization"],
                      max_model_len=cfg["max_model_len"], enforce_eager=cfg["vllm_enforce_eager"],
                      enable_prefix_caching=False, generation_config="vllm", seed=cfg["seed"])
        self.llm, self.dropped_kwargs = _construct(LLM, kwargs)

    def close(self):
        self.llm = None

    def _params(self, **kwargs):
        from vllm import SamplingParams
        obj, _ = _construct(SamplingParams, kwargs)
        return obj

    def generate(self, prompt_ids, n, temperature, max_new_tokens, seed):
        if temperature == 0 and n != 1:
            raise ValueError("greedy decoding gives one completion per prompt")
        params = [self._params(n=n, temperature=float(temperature), top_p=1.0, max_tokens=max_new_tokens,
                               stop_token_ids=[self.eos_id], seed=seed_of(seed, i), detokenize=False)
                  for i in range(len(prompt_ids))]
        outputs = self.llm.generate([{"prompt_token_ids": list(p)} for p in prompt_ids], params, use_tqdm=False)
        result = []
        for output in outputs:
            row = []
            for c in output.outputs:
                ids = list(c.token_ids)
                if c.finish_reason == "stop" and (not ids or ids[-1] != self.eos_id) and len(ids) < max_new_tokens:
                    ids.append(self.eos_id)  # stopped on EOS but the engine left it out
                row.append(cut_at_eos(ids, self.eos_id))
            result.append(row)
        return result

    def sync(self, model):
        """Copy the policy's weights (HF names) into the engine's model; vLLM's loader fuses qkv / gate_up."""
        import torch
        weights = [(name, tensor.detach()) for name, tensor in model.state_dict().items()]

        def load(engine_model):
            engine_model.load_weights(weights)

        if hasattr(self.llm, "apply_model"):
            self.llm.apply_model(load)
        else:
            executor = self.llm.llm_engine.model_executor
            worker = getattr(executor, "driver_worker", None)
            worker = getattr(worker, "worker", worker)
            load(worker.model_runner.model)
        if hasattr(self.llm, "reset_prefix_cache"):
            self.llm.reset_prefix_cache()
        torch.cuda.synchronize()

    def score(self, sequences):
        """Engine log-probability of every token after the first of each sequence (prompt_logprobs)."""
        params = self._params(max_tokens=1, temperature=1.0, prompt_logprobs=0, detokenize=False)
        outputs = self.llm.generate([{"prompt_token_ids": list(s)} for s in sequences], params, use_tqdm=False)
        return [[float(entry[token].logprob) for token, entry in zip(s[1:], o.prompt_logprobs[1:])]
                for s, o in zip(sequences, outputs)]


def make_generator(backend, model, cfg, eos_id, pad_id, use_amp, source=None, revision=None):
    if backend == "hf":
        return HFGenerator(model, eos_id, pad_id, cfg["gen_batch"], use_amp)
    if backend == "vllm":
        from train.load import TOKENIZER
        return VLLMGenerator(source, revision, TOKENIZER[0], TOKENIZER[1], eos_id, cfg)
    raise SystemExit(f"Unknown generation backend {backend!r} (hf or vllm)")
