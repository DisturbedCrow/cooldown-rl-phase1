"""Load any Phase 1 model for evaluation, RL or measurement, from one of three forms.

    model, cfg = load_model(path, device="cpu")

- a Track N training checkpoint: a ``ckpt.pt`` file or a run folder holding one
  (weights + the training config; optimizer state is ignored);
- a weights-only snapshot ``snapshots/tokens_*.pt`` (fp16 state dict), with the
  training config taken from the ``config.json`` of the run folder it sits in;
- a Hugging Face model directory (``config.json`` + safetensors/bin), e.g. the
  merge output of ``train/merge.py`` or a SmolLM2 checkpoint downloaded with
  ``huggingface_hub.snapshot_download``; also a hub id with an optional revision.

``cfg`` is the training config dict (pretrain.default_config keys) for the first
two forms and None for Hugging Face models. The tokenizer for every Phase 1
model is the pinned SmolLM2 tokenizer (``load_tokenizer``).
"""
import json
from pathlib import Path

TOKENIZER = ("HuggingFaceTB/SmolLM2-135M", "93efa2f097d58c2a74874c7e644dbc9b0cee75a2")  # = data/build.py


def _from_state(state, cfg, device, dtype):
    from train.pretrain import build_model
    model = build_model(cfg)
    model.load_state_dict({k: v.float() for k, v in state.items()})
    return model.to(device=device, dtype=dtype).eval()


def load_model(path, device="cpu", dtype=None, revision=None):
    import torch
    dtype = dtype or torch.float32
    p = Path(str(path))
    if p.is_dir() and (p / "ckpt.pt").exists() and not (p / "model.safetensors").exists():
        p = p / "ckpt.pt"
    if p.is_file() and p.suffix == ".pt":
        blob = torch.load(p, map_location="cpu", weights_only=False)
        if isinstance(blob, dict) and "model" in blob and "config" in blob:
            return _from_state(blob["model"], blob["config"], device, dtype), blob["config"]
        run_dir = p.parent.parent if p.parent.name == "snapshots" else p.parent
        cfg = json.loads((run_dir / "config.json").read_text())
        cfg.pop("branched_from", None)
        return _from_state(blob, cfg, device, dtype), cfg
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(str(path), revision=revision, torch_dtype=dtype)
    return model.to(device).eval(), None


def load_tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(TOKENIZER[0], revision=TOKENIZER[1])
