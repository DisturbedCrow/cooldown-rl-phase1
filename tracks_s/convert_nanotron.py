"""Convert a nanotron Llama checkpoint (SmolLM2-135M ``135M/pre-decay``) into Track S's starting point.

    python -m tracks_s.convert_nanotron --nanotron <.../135M/pre-decay> --out <dir> \\
        [--optimizer auto|carry|fresh] [--overrides '{"micro_batch": 16}'] \\
        [--manifest results/stage1/S-manifest.json] [--target_device cuda]

Writes under --out:

- ``hf/``: a Hugging Face ``LlamaForCausalLM`` directory (config.json + fp32
  model.safetensors) with the checkpoint's own architecture flags
  (rms_norm_eps, rope_theta, max_position_embeddings); ``train.load.load_model``
  reads it.
- ``ckpt/ckpt.pt`` + ``ckpt/ckpt.json``: the exact format
  ``train.pretrain.save_checkpoint`` writes ({"model", "opt", "scaler",
  "config", step, tokens, nonfinite, segments}) plus a ``source`` provenance
  key that ``train()`` ignores. A Track S run starts from it with
  ``train(cfg, out, init_from=[<out>/ckpt])`` (or ``resume_from``); the config
  is ``track_s_config()`` and every Track S run must use the same identity keys.
- ``conversion.json``: what was converted and every check made.

The layout this reads (one file per parameter, fused QKV and gate/up, the
AdamW state with fp32 master weights in ``gradient_accumulator``) is documented
in ``tracks_s/README.md``. Only tp=1, pp=1 checkpoints are accepted (SmolLM2-135M
is tp=1, pp=1, dp=64 with ZeRO stage 0, so its optimizer state is one file).

Optimizer state: ``carry`` maps nanotron's exp_avg / exp_avg_sq (and step) onto
the AdamW groups ``train()`` builds and refuses if the mapping is not clean;
``fresh`` writes an empty AdamW state; ``auto`` carries when clean and otherwise
writes a fresh state and records why. Either way the LR re-warms over
``rewarm_steps`` (default 200) because Track S counts its own tokens from 0 and
``warmup_tokens = rewarm_steps * tokens_per_step``.
"""
import argparse
import ast
import json
import math
from pathlib import Path
import re
import shutil
import tempfile

REWARM_STEPS = 200
# Track S settings that are identity keys of every run started from the converted
# checkpoint (see README "Track S config"). Overridable, but then every branch
# must use the same overrides.
TRACK_S_DEFAULTS = dict(seq=1024, micro_batch=16, accum=16, weight_decay=0.01, grad_clip=1.0, seed=0,
                        fused_adamw=True, compile=True, eval_every_tokens=10_000_000, eval_batches=20)
# train() hard-codes these AdamW settings; carried moments are only meaningful if they match.
TRAIN_BETAS, TRAIN_EPS = (0.9, 0.95), 1e-8
OPTIMIZER_FILE = "optimizer_pp-0-of-1_tp-0-of-1_exp-0-of-1.pt"
EMBED = "model.token_position_embeddings.pp_block.token_embedding.weight"
FINAL_NORM = "model.final_layer_norm.pp_block.weight"
# Minimum fraction of elements where bf16(fp32 master) equals the saved bf16 weight,
# per tensor, for the master weights (and so the per-name optimizer mapping) to count as consistent.
MASTER_MATCH_MIN = 0.999
SHAPE_KEYS = ("hidden_size", "intermediate_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads")


# ----------------------------------------------------------------------------- reading


def _weight_name(rel_path):
    """model/decoder/0/pp_block/attn/qkv_proj/model_weight_....safetensors -> model.decoder.0.pp_block.attn.qkv_proj.weight"""
    return ".".join(rel_path.parts[:-1]) + ".weight"


def read_weights(folder):
    """nanotron model weights {name: tensor} from <folder>/model/**/model_weight*.safetensors (tp=1, pp=1 only)."""
    from safetensors import safe_open
    root = Path(folder) / "model"
    weights, metadata = {}, {}
    for path in sorted(root.rglob("*.safetensors")):
        m = re.fullmatch(r"model_weight(?:_pp-rank-(\d+)-of-(\d+)_tp-rank-(\d+)-of-(\d+))?\.safetensors", path.name)
        if not m:
            raise SystemExit(f"Unexpected weight file {path}")
        if m.group(1) is not None and (m.group(2), m.group(4)) != ("1", "1"):
            raise SystemExit(f"Pipeline/tensor-parallel shards are not supported: {path.name}")
        with safe_open(str(path), framework="pt") as f:
            meta = f.metadata() or {}
            tensor = f.get_tensor("data")
        if "unsharded_shape" in meta and tuple(ast.literal_eval(meta["unsharded_shape"])) != tuple(tensor.shape):
            raise SystemExit(f"{path}: stored shape {tuple(tensor.shape)} != unsharded_shape {meta['unsharded_shape']}")
        name = _weight_name(path.relative_to(root))
        weights[name], metadata[name] = tensor, meta
    if not weights:
        raise SystemExit(f"No nanotron weights under {root}")
    return weights, metadata


def nanotron_lr(step, sched):
    """nanotron's LambdaLR value at ``step`` for linear warmup + linear/none decay (config.yaml learning_rate_scheduler)."""
    lr, warm = sched["learning_rate"], sched.get("lr_warmup_steps") or 0
    start, steps = sched.get("lr_decay_starting_step"), sched.get("lr_decay_steps")
    floor = sched.get("min_decay_lr") or 0.0
    if warm and step < warm:
        return lr * step / warm
    if sched.get("lr_decay_style") and start is not None and steps:
        if step >= start + steps:
            return floor
        if step >= start:
            if sched["lr_decay_style"] != "linear":
                raise SystemExit(f"Decay style {sched['lr_decay_style']} not implemented")
            return floor + (lr - floor) * (steps - (step - start)) / steps
    return lr


def read_checkpoint(folder, with_optimizer=True):
    """Everything the conversion needs from one nanotron checkpoint folder."""
    import torch
    import yaml
    folder = Path(folder)
    model_config = json.loads((folder / "model_config.json").read_text())
    metadata = json.loads((folder / "checkpoint_metadata.json").read_text())
    train_config = yaml.safe_load((folder / "config.yaml").read_text()) if (folder / "config.yaml").exists() else None
    pp = train_config["parallelism"]["pp"] if train_config else 1
    if metadata.get("tp") != 1 or pp != 1:
        raise SystemExit(f"Only tp=1, pp=1 checkpoints are supported, got tp={metadata.get('tp')} pp={pp}")
    weights, weight_meta = read_weights(folder)
    step = metadata["metas"]["last_train_step"]
    seq = train_config["tokens"]["sequence_length"] if train_config else None
    samples = metadata["metas"]["consumed_train_samples"]
    info = {"model_config": model_config, "metadata": metadata, "train_config": train_config,
            "weights": weights, "weight_meta": weight_meta, "step": step,
            "tokens": samples * seq if seq else None, "optimizer": None, "optimizer_missing": None}
    lr = {"scheduler_file": None, "config_yaml": None}
    sched_path = folder / "lr_scheduler" / "lr_scheduler.pt"
    if sched_path.exists():
        sched = torch.load(sched_path, map_location="cpu", weights_only=True)
        lr["scheduler_file"] = sorted(set(sched["_last_lr"]))
        lr["scheduler_last_epoch"] = sched.get("last_epoch")
    if train_config:
        lr["config_yaml"] = nanotron_lr(step, train_config["optimizer"]["learning_rate_scheduler"])
    info["lr"] = lr
    opt_path = folder / "optimizer" / OPTIMIZER_FILE
    others = sorted(p.name for p in (folder / "optimizer").glob("optimizer_*.pt")) if (folder / "optimizer").exists() else []
    if not with_optimizer:
        info["optimizer_missing"] = "not requested"
    elif not opt_path.exists():
        info["optimizer_missing"] = f"{opt_path.name} not found (found: {others})"
    elif others != [OPTIMIZER_FILE]:
        info["optimizer_missing"] = f"sharded optimizer state not supported: {others}"
    else:
        info["optimizer"] = torch.load(opt_path, map_location="cpu", weights_only=True, mmap=True)
    return info


def peak_lr_of(info):
    """The LR nanotron would use at the checkpoint's next step: the scheduler file's _last_lr, else config.yaml."""
    lr = info["lr"]
    if lr["scheduler_file"]:
        if len(lr["scheduler_file"]) != 1:
            raise SystemExit(f"Parameter groups have different LRs: {lr['scheduler_file']}")
        return lr["scheduler_file"][0], "lr_scheduler/lr_scheduler.pt _last_lr"
    if lr["config_yaml"] is not None:
        return lr["config_yaml"], "config.yaml learning_rate_scheduler at last_train_step"
    raise SystemExit("No LR information in the checkpoint")


# ----------------------------------------------------------------------------- mapping


def layout(mc):
    """[(nanotron name, [(hf name, first row, end row)])] for every parameter; rows split dim 0."""
    hd = mc["hidden_size"] // mc["num_attention_heads"]
    q, kv, inter = mc["num_attention_heads"] * hd, mc["num_key_value_heads"] * hd, mc["intermediate_size"]
    table = [(EMBED, [("model.embed_tokens.weight", None, None)])]
    for i in range(mc["num_hidden_layers"]):
        nt, hf = f"model.decoder.{i}.pp_block.", f"model.layers.{i}."
        table += [
            (nt + "input_layernorm.weight", [(hf + "input_layernorm.weight", None, None)]),
            (nt + "attn.qkv_proj.weight", [(hf + "self_attn.q_proj.weight", 0, q),
                                           (hf + "self_attn.k_proj.weight", q, q + kv),
                                           (hf + "self_attn.v_proj.weight", q + kv, q + 2 * kv)]),
            (nt + "attn.o_proj.weight", [(hf + "self_attn.o_proj.weight", None, None)]),
            (nt + "post_attention_layernorm.weight", [(hf + "post_attention_layernorm.weight", None, None)]),
            (nt + "mlp.gate_up_proj.weight", [(hf + "mlp.gate_proj.weight", 0, inter),
                                              (hf + "mlp.up_proj.weight", inter, 2 * inter)]),
            (nt + "mlp.down_proj.weight", [(hf + "mlp.down_proj.weight", None, None)]),
        ]
    table.append((FINAL_NORM, [("model.norm.weight", None, None)]))
    return table


def to_hf(tensors, mc, dtype=None):
    """Split nanotron-named tensors (weights or any per-element optimizer state) into HF names."""
    import torch
    dtype = dtype or torch.float32
    table = layout(mc)
    missing = sorted({nt for nt, _ in table} - set(tensors))
    extra = sorted(set(tensors) - {nt for nt, _ in table})
    if missing or extra:
        raise SystemExit(f"Checkpoint parameters do not match the model config: missing {missing[:5]}, extra {extra[:5]}")
    out = {}
    for nt, parts in table:
        tensor = tensors[nt]
        rows = parts[-1][2]
        if rows is not None and tensor.shape[0] != rows:
            raise SystemExit(f"{nt}: {tensor.shape[0]} rows, expected {rows} for the fused split")
        for hf, a, b in parts:
            piece = tensor if a is None else tensor[a:b]
            out[hf] = piece.to(dtype).contiguous().clone()
    return out


def interleave_permute(w, n_heads):
    """Reorder each head's rows from interleaved-pair RoPE order to half-split order (the Meta->HF permute)."""
    rows, cols = w.shape
    hd = rows // n_heads
    return w.view(n_heads, hd // 2, 2, cols).transpose(1, 2).reshape(rows, cols)


def shape_name(mc):
    from train.pretrain import SHAPES
    dims = {k: mc[k] for k in SHAPE_KEYS}
    for name, shape in SHAPES.items():
        if {k: shape.get(k) for k in SHAPE_KEYS} == dims:
            return name
    raise SystemExit(f"No train.pretrain.SHAPES entry has dims {dims}")


def check_optimizer(info):
    """(clean, problems, stats, moments) where moments maps nanotron name -> {master, exp_avg, exp_avg_sq, step}."""
    import torch
    blob, weights = info["optimizer"], info["weights"]
    if blob is None:
        return False, [f"no optimizer state: {info['optimizer_missing']}"], {}, None
    problems, stats = [], {}
    for key in ("state", "param_groups", "names", "gradient_accumulator"):
        if key not in blob:
            problems.append(f"optimizer file has no '{key}'")
    if problems:
        return False, problems, stats, None
    names = blob["names"]
    if sorted(names.values()) != sorted(weights):
        problems.append("optimizer 'names' differ from the model weight names")
        return False, problems, stats, None
    groups = [{k: v for k, v in g.items() if k not in ("params", "lr", "initial_lr")} for g in blob["param_groups"]]
    distinct = {json.dumps(g, sort_keys=True, default=str) for g in groups}
    stats["param_groups"] = len(blob["param_groups"])
    stats["group_hyperparameters"] = groups[0] if groups else None
    if len(distinct) != 1:
        problems.append(f"{len(distinct)} distinct parameter-group settings")
    elif tuple(groups[0].get("betas", ())) != TRAIN_BETAS or groups[0].get("eps") != TRAIN_EPS:
        problems.append(f"betas/eps {groups[0].get('betas')}/{groups[0].get('eps')} differ from train()'s {TRAIN_BETAS}/{TRAIN_EPS}")
    index = {}
    for group in blob["param_groups"]:
        for i in group["params"]:
            index[i] = names[i]
    if sorted(index) != sorted(names):
        problems.append("param_groups do not list every named parameter exactly once")
    moments, steps, match_min, master_maxdiff = {}, set(), 1.0, 0.0
    for i, name in names.items():
        state, w = blob["state"].get(i), weights[name]
        master = blob["gradient_accumulator"].get(name)
        if state is None or set(state) != {"step", "exp_avg", "exp_avg_sq"}:
            problems.append(f"{name}: state keys {sorted(state) if state else None}")
            continue
        if tuple(state["exp_avg"].shape) != tuple(w.shape) or tuple(state["exp_avg_sq"].shape) != tuple(w.shape):
            problems.append(f"{name}: moment shape {tuple(state['exp_avg'].shape)} != weight {tuple(w.shape)}")
            continue
        if master is None or tuple(master.shape) != tuple(w.shape):
            problems.append(f"{name}: fp32 master weight missing or misshaped")
            continue
        if not (torch.isfinite(state["exp_avg"]).all() and torch.isfinite(state["exp_avg_sq"]).all()
                and (state["exp_avg_sq"] >= 0).all()):
            problems.append(f"{name}: non-finite or negative moments")
        equal = float((master.to(w.dtype) == w).float().mean())
        match_min = min(match_min, equal)
        master_maxdiff = max(master_maxdiff, float((master.float() - w.float()).abs().max()))
        steps.add(float(state["step"]))
        moments[name] = {"master": master, "exp_avg": state["exp_avg"], "exp_avg_sq": state["exp_avg_sq"]}
    stats["adam_step"] = sorted(steps)
    stats["master_bf16_match_min_fraction"] = match_min
    stats["master_vs_bf16_max_abs_diff"] = master_maxdiff
    if steps != {float(info["step"])}:
        problems.append(f"AdamW step counts {sorted(steps)[:3]} != last_train_step {info['step']}")
    if match_min < MASTER_MATCH_MIN:
        problems.append(f"bf16(master) matches the saved weights on only {match_min:.4f} of elements of some tensor")
    return not problems, problems, stats, (moments if not problems else None)


# ----------------------------------------------------------------------------- reference forward


def reference_forward(weights, mc, ids):
    """Logits of a nanotron Llama straight from its fused tensors, without transformers.

    Implements the architecture the checkpoint's model_config describes: RMSNorm,
    fused QKV with GQA, half-split (non-interleaved) RoPE, SwiGLU from the fused
    gate/up, tied output embedding. It checks the conversion's splits and the HF
    config against an independent forward; it shares the RoPE-layout assumption,
    which convert_job checks separately (README "Checks").
    """
    import torch
    if mc.get("rope_interleaved"):
        raise SystemExit("reference_forward implements non-interleaved RoPE only")
    f = {k: v.float() for k, v in weights.items()}
    eps, theta = mc["rms_norm_eps"], mc["rope_theta"]
    nh, nkv = mc["num_attention_heads"], mc["num_key_value_heads"]
    hd = mc["hidden_size"] // nh
    inter = mc["intermediate_size"]
    b, t = ids.shape

    def norm(x, w):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w

    inv = 1.0 / theta ** (torch.arange(0, hd, 2, dtype=torch.float64) / hd)
    ang = torch.arange(t, dtype=torch.float64)[:, None] * inv[None, :]
    cos, sin = torch.cat([ang, ang], -1).cos().float(), torch.cat([ang, ang], -1).sin().float()

    def rope(x):  # (b, heads, t, hd)
        half = torch.cat([-x[..., hd // 2:], x[..., :hd // 2]], -1)
        return x * cos + half * sin

    mask = torch.full((t, t), float("-inf")).triu(1)
    x = f[EMBED][ids]
    for i in range(mc["num_hidden_layers"]):
        p = f"model.decoder.{i}.pp_block."
        h = norm(x, f[p + "input_layernorm.weight"])
        qkv = h @ f[p + "attn.qkv_proj.weight"].T
        q, k, v = qkv.split([nh * hd, nkv * hd, nkv * hd], -1)
        q = rope(q.view(b, t, nh, hd).transpose(1, 2))
        k = rope(k.view(b, t, nkv, hd).transpose(1, 2)).repeat_interleave(nh // nkv, dim=1)
        v = v.view(b, t, nkv, hd).transpose(1, 2).repeat_interleave(nh // nkv, dim=1)
        att = torch.softmax(q @ k.transpose(-1, -2) / math.sqrt(hd) + mask, -1) @ v
        x = x + att.transpose(1, 2).reshape(b, t, nh * hd) @ f[p + "attn.o_proj.weight"].T
        h = norm(x, f[p + "post_attention_layernorm.weight"])
        gate, up = (h @ f[p + "mlp.gate_up_proj.weight"].T).split([inter, inter], -1)
        x = x + (torch.nn.functional.silu(gate) * up) @ f[p + "mlp.down_proj.weight"].T
    return norm(x, f[FINAL_NORM]) @ f[EMBED].T


# ----------------------------------------------------------------------------- writing


def hf_config(mc):
    from transformers import LlamaConfig
    return LlamaConfig(
        vocab_size=mc["vocab_size"], hidden_size=mc["hidden_size"], intermediate_size=mc["intermediate_size"],
        num_hidden_layers=mc["num_hidden_layers"], num_attention_heads=mc["num_attention_heads"],
        num_key_value_heads=mc["num_key_value_heads"], hidden_act=mc.get("hidden_act", "silu"),
        max_position_embeddings=mc["max_position_embeddings"], rms_norm_eps=mc["rms_norm_eps"],
        rope_theta=mc["rope_theta"], rope_scaling=mc.get("rope_scaling"),
        tie_word_embeddings=mc.get("tie_word_embeddings", True), bos_token_id=mc.get("bos_token_id"),
        eos_token_id=mc.get("eos_token_id"), initializer_range=mc.get("initializer_range", 0.02),
        attention_bias=False, mlp_bias=False, architectures=["LlamaForCausalLM"], torch_dtype="float32")


def manifest_data_id(manifest_path):
    """train.pretrain.data_id for a Stage 1 manifest file (the train data the config is tied to)."""
    from train.pretrain import data_id
    with tempfile.TemporaryDirectory() as tmp:
        shutil.copy(manifest_path, Path(tmp) / "manifest.json")
        (Path(tmp) / "train").mkdir()
        return data_id(Path(tmp) / "train")


def track_s_config(peak_lr, shape, vocab_size, rewarm_steps=REWARM_STEPS, data_id=None, **overrides):
    """default_config for Track S: re-warm over rewarm_steps to peak_lr, then constant.

    Track S counts its own tokens from 0 at the converted checkpoint, so the
    re-warm is plain ``warmup_tokens``. total_tokens defaults to the end of the
    re-warm; branches change only SCHEDULE_KEYS.
    """
    from train.pretrain import default_config
    settings = {**TRACK_S_DEFAULTS, **{k: v for k, v in overrides.items() if k not in ("warmup_tokens", "total_tokens")}}
    cfg = default_config(shape=shape, vocab_size=vocab_size, peak_lr=peak_lr, **settings)
    tokens_per_step = cfg["micro_batch"] * cfg["accum"] * cfg["seq"]
    cfg["warmup_tokens"] = overrides.get("warmup_tokens", rewarm_steps * tokens_per_step)
    cfg["total_tokens"] = overrides.get("total_tokens", cfg["warmup_tokens"])
    cfg["data_id"] = data_id
    return cfg


def optimizer_state(model, cfg, moments, step, fused):
    """AdamW state_dict laid out exactly as train() builds its groups (decay = dim >= 2, in named_parameters order)."""
    import torch
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        (decay if param.dim() >= 2 else no_decay).append(param)
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": cfg["weight_decay"]},
                             {"params": no_decay, "weight_decay": 0.0}],
                            lr=cfg["peak_lr"], betas=TRAIN_BETAS)
    if moments is not None:
        for name, param in model.named_parameters():
            opt.state[param] = {"step": torch.tensor(float(step)),
                                "exp_avg": moments["exp_avg"][name].float().contiguous(),
                                "exp_avg_sq": moments["exp_avg_sq"][name].float().contiguous()}
    state = opt.state_dict()
    for group in state["param_groups"]:
        group["fused"] = fused  # what train() constructs; GradScaler + a fused/unfused mismatch fails at step()
    return state


def convert(nanotron, out, optimizer="auto", overrides=None, manifest=None, rewarm_steps=REWARM_STEPS,
            target_device="cuda", shape=None):
    """Convert one nanotron checkpoint folder; returns the conversion report (also written to out/conversion.json)."""
    import torch
    from train.pretrain import build_model
    if optimizer not in ("auto", "carry", "fresh"):
        raise SystemExit(f"--optimizer must be auto, carry or fresh, not {optimizer}")
    out = Path(out)
    info = read_checkpoint(nanotron, with_optimizer=optimizer != "fresh")
    mc = info["model_config"]
    if mc.get("rope_interleaved"):
        raise SystemExit("Interleaved RoPE checkpoints need a Q/K row permutation that is not implemented")
    clean, problems, stats, moments = check_optimizer(info) if optimizer != "fresh" else \
        (False, ["fresh state requested"], {}, None)
    if optimizer == "carry" and not clean:
        raise SystemExit(f"Optimizer state does not map cleanly: {problems}")
    use_moments = clean and optimizer in ("auto", "carry")
    if clean:
        source_tensors, weights_source = {n: m["master"] for n, m in moments.items()}, "fp32 master weights (optimizer gradient_accumulator)"
    else:
        source_tensors, weights_source = info["weights"], "bf16 model weights, upcast to fp32"
    hf_state = to_hf(source_tensors, mc)
    peak_lr, peak_source = peak_lr_of(info)
    overrides = dict(overrides or {})
    if "peak_lr" in overrides:
        peak_lr, peak_source = overrides.pop("peak_lr"), "override"
    shape = shape or shape_name(mc)
    data_id = manifest_data_id(manifest) if manifest else None
    cfg = track_s_config(peak_lr, shape, mc["vocab_size"], rewarm_steps, data_id, **overrides)

    # (a) HF directory with the checkpoint's own architecture flags.
    from transformers import LlamaForCausalLM
    hf_dir = out / "hf"
    hf_model = LlamaForCausalLM(hf_config(mc))
    hf_model.load_state_dict({**hf_state, "lm_head.weight": hf_state["model.embed_tokens.weight"]}, strict=True)
    hf_model.save_pretrained(str(hf_dir), safe_serialization=True)
    del hf_model

    # (b) ckpt.pt in train.pretrain's format.
    model = build_model(cfg)
    model.load_state_dict({**hf_state, "lm_head.weight": hf_state["model.embed_tokens.weight"]}, strict=True)
    hf_moments = None
    if use_moments:
        hf_moments = {key: to_hf({n: m[key] for n, m in moments.items()}, mc) for key in ("exp_avg", "exp_avg_sq")}
    fused = bool(cfg["fused_adamw"]) and target_device.startswith("cuda")
    opt_state = optimizer_state(model, cfg, hf_moments, info["step"], fused)
    state = {"step": 0, "tokens": 0, "nonfinite": 0, "segments": 0}
    source = {
        "nanotron_folder": str(nanotron), "nanotron_step": info["step"], "nanotron_tokens": info["tokens"],
        "peak_lr": peak_lr, "peak_lr_source": peak_source, "weights_source": weights_source,
        "optimizer": "carried exp_avg/exp_avg_sq (AdamW step = nanotron step)" if use_moments else "fresh AdamW state",
        "rewarm_steps": rewarm_steps, "note": "Track S step/tokens count from 0 at this checkpoint",
    }
    ckpt_dir = out / "ckpt"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    tmp = ckpt_dir / "ckpt.pt.tmp"
    torch.save({"model": model.state_dict(), "opt": opt_state, "scaler": None, "config": cfg, **state,
                "source": source}, tmp)
    tmp.replace(ckpt_dir / "ckpt.pt")
    (ckpt_dir / "ckpt.json").write_text(json.dumps({**state, "config": cfg, "source": source}, indent=2) + "\n")

    eps_ckpt, eps_build = mc["rms_norm_eps"], model.config.rms_norm_eps
    report = {
        "nanotron": str(nanotron), "step": info["step"], "tokens": info["tokens"],
        "metadata": info["metadata"], "model_config": mc,
        "lr": {**info["lr"], "peak_lr": peak_lr, "peak_lr_source": peak_source},
        "optimizer": {"requested": optimizer, "used": "carry" if use_moments else "fresh", "clean": clean,
                      "problems": problems, "stats": stats},
        "weights_source": weights_source, "shape": shape, "config": cfg, "fused_in_opt_groups": fused,
        "rms_norm_eps": {"checkpoint": eps_ckpt, "build_model": eps_build, "match": eps_ckpt == eps_build},
        "rope_theta": {"checkpoint": mc["rope_theta"], "build_model": getattr(model.config, "rope_theta", None),
                       "match": float(mc["rope_theta"]) == float(getattr(model.config, "rope_theta", -1))},
        "outputs": {"hf": str(hf_dir), "ckpt": str(ckpt_dir / "ckpt.pt")},
        "layout": [[nt, [hf for hf, _, _ in parts]] for nt, parts in layout(mc)[:8]],
    }
    (out / "conversion.json").write_text(json.dumps(report, indent=2, default=str) + "\n")
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--nanotron", required=True, help="Checkpoint folder (holds model/, optimizer/, config.yaml ...)")
    p.add_argument("--out", required=True)
    p.add_argument("--optimizer", default="auto", choices=("auto", "carry", "fresh"))
    p.add_argument("--overrides", default="{}", help="JSON default_config overrides (identity keys of Track S)")
    p.add_argument("--manifest", help="Stage 1 manifest of the Track S data (sets config data_id)")
    p.add_argument("--rewarm_steps", type=int, default=REWARM_STEPS)
    p.add_argument("--target_device", default="cuda", help="Device the Track S runs train on (sets AdamW 'fused')")
    args = p.parse_args()
    report = convert(args.nanotron, args.out, args.optimizer, json.loads(args.overrides), args.manifest,
                     args.rewarm_steps, args.target_device)
    print(json.dumps({k: report[k] for k in ("step", "tokens", "optimizer", "weights_source", "rms_norm_eps")},
                     indent=2, default=str))


if __name__ == "__main__":
    main()
