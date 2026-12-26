"""Kaggle CPU job: convert SmolLM2-135M's nanotron pre-decay checkpoint and check it (Track S start).

Steps (``convert_report.json`` is rewritten after each, so a killed run keeps what finished):

1. Find the Track S ``val_mix`` shards under the mounted kernel source and check
   their sha256 against the committed ``results/stage1/S-manifest.json`` (fails
   in seconds, before any download, if the source is not mounted).
2. ``snapshot_download`` HuggingFaceTB/SmolLM2-nanotron-ckpt at a pinned
   revision, only ``135M/pre-decay/*`` (1.88 GB, incl. the 1.6 GB optimizer
   file) and the model weights + metadata of ``135M/final`` (0.27 GB, no
   optimizer).
3. ``tracks_s.convert_nanotron.convert`` -> /kaggle/working/track_s/{hf, ckpt/ckpt.pt, conversion.json}.
4. Checks (README "Checks"):
   - logits of the converted HF model vs ``reference_forward`` (an independent
     forward on the raw fused nanotron tensors) and vs the ckpt.pt model;
   - nanotron ``135M/final`` converted with the same code vs the released
     HF SmolLM2-135M weights (exact equality would verify the whole mapping);
   - Q/K RoPE row order, K/V order and gate/up order of the converted
     pre-decay model against the HF intermediate checkpoint ``step-1440000``
     (the nearest earlier step), by cosine similarity: the chosen layout must
     beat each alternative in every layer;
   - val_mix loss on the same fixed batches (TokenStream seed 10007, the
     batches ``train.pretrain.evaluate`` uses) for pre-decay, the final model
     (pinned revision), step-1440000, step-1680000 and nanotron-final; the
     pre-decay minus final gap is paired over batches and must be > 0 with
     z > 3.
5. Exit 1 if any gate fails (the kernel then shows as failed).

Token count: --batches x --micro_batch sequences of --seq tokens; the default
64 x 8 x 1024 = 524,288 input tokens (523,776 predicted) per model, the same
tokens for every model. A forward of the 135M model over them takes very
roughly 20-45 min on a Kaggle CPU (an estimate, not measured), so the full job
is a few hours of free CPU time.

Kaggle (account ``second`` = gvivek008, which owns the data kernel; CPU, no GPU quota).
Smoke first, then the real job; add ``--push`` only after reading the rendered kernel::

    python kaggle_harness/push_job.py --account second --slug cooldown-phase1-s2-convert-s-smoke \\
      --job tracks_s.convert_job --cpu --pip transformers==4.57.6 \\
      --sources gvivek008/cooldown-phase1-s1-data-s \\
      --job-args '["--smoke"]'

    python kaggle_harness/push_job.py --account second --slug cooldown-phase1-s2-convert-s \\
      --job tracks_s.convert_job --cpu --pip transformers==4.57.6 \\
      --sources gvivek008/cooldown-phase1-s1-data-s \\
      --job-args '[]'

Data kernel version: ``kaggle kernels output`` without ``/1`` serves version 2,
the output-less public quick-save. ``kernel_sources`` mounts differently: the
probe kernel ``vivekgupta008/cooldown-phase1-input-after-quicksave`` (run
2026-12-26, its job.json is in runs/ of the main checkout) mounted a
quick-saved data kernel unversioned and still saw ``/kaggle/input/<slug>/data``.
So ``--sources`` is given unversioned (push_job.py writes it verbatim into
``kernel_sources``; whether Kaggle accepts a ``/1`` suffix there is untested).
Step 1 fails fast with a clear message if the shards are not mounted.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tracks_s import convert_nanotron as cn  # noqa: E402

NANOTRON = ("HuggingFaceTB/SmolLM2-nanotron-ckpt", "1d4b5389c70476e372ebe3666a3040cdc20bbeb0")
FINAL = ("HuggingFaceTB/SmolLM2-135M", "93efa2f097d58c2a74874c7e644dbc9b0cee75a2")
INTERMEDIATE = "HuggingFaceTB/SmolLM2-135M-intermediate-checkpoints"
INTERMEDIATE_REVS = {"step_1440000": "7d524e6e0203ec6caf26212aa04545791720a7f5",   # branch step-1440000
                     "step_1680000": "0358168bedba488ef105b46bcab4fba876bc4d08"}   # branch step-1680000
MANIFEST = ROOT / "results/stage1/S-manifest.json"
EVAL_SEED = 10_007  # = train.pretrain._eval_stream
GAP_Z_MIN = 3.0
NEAREST_LOSS_TOL = 0.15  # |loss(pre-decay) - loss(step-1440000)|: both are stable-phase checkpoints at LR 3e-3
LOGITS_TOL = 1e-3


def sha256(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def find_val_dir(input_root):
    """The mounted Track S val_mix folder (<...>/S/val_mix holding *.bin)."""
    found = sorted({p for p in Path(input_root).rglob("val_mix") if p.is_dir() and p.parent.name == "S"
                    and any(p.glob("*.bin"))})
    if not found:
        raise SystemExit(f"No S/val_mix/*.bin under {input_root}: the kernel source "
                         "gvivek008/cooldown-phase1-s1-data-s is not mounted or mounted a version without outputs")
    if len(found) > 1:
        raise SystemExit(f"Several S/val_mix folders mounted: {found}")
    return found[0]


def verify_shards(val_dir, manifest):
    want = {Path(f["file"]).name: f["sha256"] for f in manifest["files"] if "/val_mix/" in "/" + f["file"]}
    have = {p.name for p in Path(val_dir).glob("*.bin")}
    result = {"checked": 0, "mismatched": [], "missing": sorted(set(want) - have), "extra": sorted(have - set(want))}
    for name in sorted(set(want) & have):
        result["checked"] += 1
        if sha256(Path(val_dir) / name) != want[name]:
            result["mismatched"].append(name)
    return result


def paired_gap(a, b):
    """mean(a - b) over paired batches, its standard error and z = mean / se."""
    diffs = [x - y for x, y in zip(a, b)]
    mean = sum(diffs) / len(diffs)
    if len(diffs) < 2:
        return {"mean": mean, "se": float("nan"), "z": float("nan"), "batches": len(diffs)}
    se = statistics.stdev(diffs) / math.sqrt(len(diffs))
    z = mean / se if se > 0 else math.copysign(float("inf"), mean) if mean else float("nan")
    return {"mean": mean, "se": se, "z": z, "batches": len(diffs)}


def _cos(a, b):
    a, b = a.flatten().double(), b.flatten().double()
    return float(a @ b / (a.norm() * b.norm()))


def layout_check(converted, reference, mc):
    """Per-layer cosine similarity of the chosen split vs the alternatives, against a nearby HF checkpoint."""
    nh, nkv = mc["num_attention_heads"], mc["num_key_value_heads"]
    families = {"q_rope_order": [], "k_rope_order": [], "k_vs_v": [], "gate_vs_up": []}
    for i in range(mc["num_hidden_layers"]):
        a, h = f"model.layers.{i}.self_attn.", f"model.layers.{i}.mlp."
        q, k, v = (converted[a + n + "_proj.weight"] for n in "qkv")
        families["q_rope_order"].append((_cos(q, reference[a + "q_proj.weight"]),
                                         _cos(cn.interleave_permute(q, nh), reference[a + "q_proj.weight"])))
        families["k_rope_order"].append((_cos(k, reference[a + "k_proj.weight"]),
                                         _cos(cn.interleave_permute(k, nkv), reference[a + "k_proj.weight"])))
        families["k_vs_v"].append((_cos(k, reference[a + "k_proj.weight"]), _cos(v, reference[a + "k_proj.weight"])))
        families["gate_vs_up"].append((_cos(converted[h + "gate_proj.weight"], reference[h + "gate_proj.weight"]),
                                       _cos(converted[h + "up_proj.weight"], reference[h + "gate_proj.weight"])))
    result = {}
    for name, pairs in families.items():
        result[name] = {"chosen_min": min(c for c, _ in pairs), "alternative_max": max(x for _, x in pairs),
                        "layers_where_chosen_wins": sum(c > x for c, x in pairs), "layers": len(pairs)}
    whole = [_cos(converted[k], reference[k]) for k in converted if k in reference]
    result["all_tensors_cos"] = {"min": min(whole), "median": statistics.median(whole), "tensors": len(whole)}
    result["ok"] = all(r["layers_where_chosen_wins"] == r["layers"] for n, r in result.items() if n in families)
    return result


def fixed_batch_losses(model, val_dir, vocab_size, seq, micro_batch, batches):
    """Per-batch mean loss on the fixed eval batches (same ids for every model)."""
    import torch
    from train.pretrain import TokenStream
    stream = TokenStream(str(val_dir), vocab_size, seq, seed=EVAL_SEED)
    losses = []
    with torch.inference_mode():
        for index in range(batches):
            ids = stream.batch(index, micro_batch)
            losses.append(float(model(input_ids=ids, labels=ids).loss.float()))
    return losses


def hf_state(model):
    return {k: v.detach().float() for k, v in model.state_dict().items() if k != "lm_head.weight"}


def main(argv=None):
    import torch
    p = argparse.ArgumentParser()
    p.add_argument("--input", default="/kaggle/input")
    p.add_argument("--out", default="/kaggle/working")
    p.add_argument("--downloads", default="/kaggle/temp/hub")
    p.add_argument("--batches", type=int, default=64)
    p.add_argument("--micro_batch", type=int, default=8)
    p.add_argument("--seq", type=int, default=1024)
    p.add_argument("--optimizer", default="auto", choices=("auto", "carry", "fresh"))
    p.add_argument("--overrides", default="{}", help="Track S identity overrides passed to convert()")
    p.add_argument("--smoke", action="store_true", help="2 batches of 2 x 128 tokens per model; same downloads")
    args = p.parse_args(argv)
    if args.smoke:
        args.batches, args.micro_batch, args.seq = 2, 2, 128
    torch.set_num_threads(os.cpu_count() or 1)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    report = {"started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(started)), "smoke": args.smoke,
              "args": vars(args), "pins": {"nanotron": NANOTRON, "final": FINAL,
                                           "intermediate": {k: [INTERMEDIATE, v] for k, v in INTERMEDIATE_REVS.items()}},
              "gates": {}, "versions": {"torch": torch.__version__,
                                        "transformers": __import__("transformers").__version__}}

    def save():
        report["elapsed_seconds"] = time.time() - started
        (out / "convert_report.json").write_text(json.dumps(report, indent=2, default=str) + "\n")

    # 1. data
    manifest = json.loads(MANIFEST.read_text())
    val_dir = find_val_dir(args.input)
    shards = verify_shards(val_dir, manifest)
    mounted_manifest = val_dir.parent / "manifest.json"
    shards["mounted_manifest_identical_files"] = (json.loads(mounted_manifest.read_text())["files"] == manifest["files"]
                                                  if mounted_manifest.exists() else None)
    report["val_mix"] = {"dir": str(val_dir), **shards}
    report["gates"]["val_shards_match_manifest"] = not shards["mismatched"] and not shards["missing"]
    save()
    if not report["gates"]["val_shards_match_manifest"]:
        raise SystemExit(f"val_mix shards do not match the committed manifest: {shards}")

    # 2. downloads
    from huggingface_hub import snapshot_download
    nt_root = Path(snapshot_download(NANOTRON[0], revision=NANOTRON[1], local_dir=str(Path(args.downloads) / "nanotron"),
                                     allow_patterns=["135M/pre-decay/*", "135M/final/model/*",
                                                     "135M/final/model_config.json", "135M/final/config.yaml",
                                                     "135M/final/checkpoint_metadata.json"]))
    pre_decay, nt_final = nt_root / "135M/pre-decay", nt_root / "135M/final"
    report["downloads"] = {"nanotron_bytes": sum(f.stat().st_size for f in nt_root.rglob("*") if f.is_file())}
    save()

    # 3. convert
    conv = cn.convert(pre_decay, out / "track_s", optimizer=args.optimizer, overrides=json.loads(args.overrides),
                      manifest=MANIFEST, target_device="cuda")
    report["conversion"] = {k: conv[k] for k in ("step", "tokens", "lr", "optimizer", "weights_source", "config",
                                                 "rms_norm_eps", "rope_theta", "outputs")}
    save()

    # 4a. logits: converted HF vs independent reference forward vs ckpt.pt model
    from train.load import load_model
    from train.pretrain import TokenStream
    info = cn.read_checkpoint(pre_decay, with_optimizer=conv["optimizer"]["used"] == "carry")
    if conv["optimizer"]["used"] == "carry":
        _, _, _, moments = cn.check_optimizer(info)
        nt_tensors = {n: m["master"] for n, m in moments.items()}
    else:
        nt_tensors = info["weights"]
    ids = TokenStream(str(val_dir), conv["model_config"]["vocab_size"], min(256, args.seq), seed=EVAL_SEED + 1).batch(0, 2)
    hf_model, _ = load_model(out / "track_s" / "hf")
    ckpt_model, _ = load_model(out / "track_s" / "ckpt" / "ckpt.pt")
    with torch.inference_mode():
        got = hf_model(input_ids=ids).logits.float()
        ref = cn.reference_forward(nt_tensors, conv["model_config"], ids)
        via_ckpt = ckpt_model(input_ids=ids).logits.float()
    report["logits"] = {"tokens": int(ids.numel()), "hf_vs_reference_max_abs": float((got - ref).abs().max()),
                        "hf_vs_ckpt_max_abs": float((got - via_ckpt).abs().max()),
                        "logits_abs_max": float(got.abs().max()),
                        "note": "hf_vs_ckpt is nonzero while train.pretrain.build_model uses rms_norm_eps "
                                f"{conv['rms_norm_eps']['build_model']} instead of the checkpoint's "
                                f"{conv['rms_norm_eps']['checkpoint']}"}
    report["gates"]["logits_match_reference"] = report["logits"]["hf_vs_reference_max_abs"] < LOGITS_TOL
    del info, nt_tensors
    save()

    # 4b. nanotron final (same converter) vs released HF final weights
    final_model, _ = load_model(FINAL[0], revision=FINAL[1])
    final_hf = hf_state(final_model)
    nt_final_weights, _ = cn.read_weights(nt_final)
    nt_final_mc = json.loads((nt_final / "model_config.json").read_text())
    nt_final_hf = cn.to_hf(nt_final_weights, nt_final_mc)
    diffs = {k: float((nt_final_hf[k] - final_hf[k]).abs().max()) for k in nt_final_hf}
    report["nanotron_final_vs_hf_final"] = {
        "tensors": len(diffs), "identical_tensors": sum(d == 0.0 for d in diffs.values()),
        "max_abs_diff": max(diffs.values()), "cos": cn_cos_summary(nt_final_hf, final_hf),
        "hf_final_config": {k: getattr(final_model.config, k, None) for k in ("rope_theta", "max_position_embeddings")},
        "nanotron_final_config": {k: nt_final_mc[k] for k in ("rope_theta", "max_position_embeddings")},
        "note": "identical weights verify the converter exactly; a difference means the released model is not "
                "nanotron 135M/final as stored (it has rope_theta/max_position_embeddings of a later stage)"}
    save()

    # 4c. layout vs the nearest earlier intermediate checkpoint
    near_model, _ = load_model(INTERMEDIATE, revision=INTERMEDIATE_REVS["step_1440000"])
    converted = hf_state(hf_model)
    report["layout_vs_step_1440000"] = layout_check(converted, hf_state(near_model), conv["model_config"])
    report["gates"]["layout_matches_intermediate"] = report["layout_vs_step_1440000"]["ok"]
    del converted, nt_final_weights
    save()

    # 4d. losses on the same fixed val_mix batches
    vocab = conv["model_config"]["vocab_size"]
    tokens = {"input_tokens": args.batches * args.micro_batch * args.seq,
              "predicted_tokens": args.batches * args.micro_batch * (args.seq - 1)}
    report["eval"] = {"set": "Track S val_mix (fixed TokenStream batches, seed 10007)", **tokens,
                      "batches": args.batches, "micro_batch": args.micro_batch, "seq": args.seq, "losses": {}}

    def evaluate(name, model, batches=args.batches):
        t0 = time.time()
        losses = fixed_batch_losses(model.eval(), val_dir, vocab, args.seq, args.micro_batch, batches)
        report["eval"]["losses"][name] = {"mean": sum(losses) / len(losses), "per_batch": losses,
                                          "seconds": time.time() - t0}
        save()
        return losses

    pre = evaluate("pre_decay", hf_model)
    fin = evaluate("final", final_model)
    near = evaluate("step_1440000", near_model)
    del near_model, final_model
    eps_batches = min(8, args.batches)
    evaluate("pre_decay_via_ckpt_build_model", ckpt_model, eps_batches)
    report["eval"]["eps_effect"] = paired_gap(report["eval"]["losses"]["pre_decay_via_ckpt_build_model"]["per_batch"],
                                              pre[:eps_batches])
    del ckpt_model, hf_model
    later, _ = load_model(INTERMEDIATE, revision=INTERMEDIATE_REVS["step_1680000"])
    evaluate("step_1680000", later)
    del later
    from transformers import LlamaForCausalLM
    nt_final_model = LlamaForCausalLM(cn.hf_config(nt_final_mc))
    nt_final_model.load_state_dict({**nt_final_hf, "lm_head.weight": nt_final_hf["model.embed_tokens.weight"]})
    evaluate("nanotron_final", nt_final_model)
    del nt_final_model
    gap = paired_gap(pre, fin)
    report["eval"]["pre_decay_minus_final"] = gap
    report["eval"]["pre_decay_minus_step_1440000"] = paired_gap(pre, near)
    # The smoke run has 2 batches, too few for z; it only checks the sign.
    report["gates"]["pre_decay_clearly_above_final"] = gap["mean"] > 0 and (args.smoke or gap["z"] > GAP_Z_MIN)
    report["gates"]["pre_decay_close_to_step_1440000"] = abs(
        report["eval"]["pre_decay_minus_step_1440000"]["mean"]) < NEAREST_LOSS_TOL
    report["ok"] = all(report["gates"].values())
    save()
    print(json.dumps({"gates": report["gates"], "ok": report["ok"],
                      "losses": {k: v["mean"] for k, v in report["eval"]["losses"].items()}}, indent=2))
    return 0 if report["ok"] else 1


def cn_cos_summary(a, b):
    values = [_cos(a[k], b[k]) for k in a if k in b]
    return {"min": min(values), "median": statistics.median(values)}


if __name__ == "__main__":
    sys.exit(main())
