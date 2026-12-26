"""CPU tests for the Track S conversion (tracks_s/), on a tiny synthetic nanotron checkpoint.

The synthetic checkpoint follows the layout documented in tracks_s/README.md
(read from HuggingFaceTB/SmolLM2-nanotron-ckpt 135M/pre-decay through the Hub
API): one safetensors file per parameter under model/ with the tensor stored
as "data", fused qkv_proj and gate_up_proj, an optimizer file holding
{state, param_groups (one group per parameter), names, gradient_accumulator
(fp32 master weights as views of one flat buffer)}, lr_scheduler.pt, and the
metadata/config files. No number from these tests is a result about SmolLM2.
"""
import contextlib
import io
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import torch

from train import pretrain
from train.load import load_model
from tracks_s import convert_nanotron as cn
from tracks_s import convert_job

# Tiny GQA model (4 query heads, 2 KV heads) so the fused-QKV split is exercised with kv < heads.
SHAPE = dict(hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2)
MC = dict(bos_token_id=0, eos_token_id=0, hidden_act="silu", initializer_range=0.04, is_llama_config=True,
          max_position_embeddings=64, pad_token_id=None, pretraining_tp=1, rms_norm_eps=1e-5, rope_scaling=None,
          rope_theta=10000.0, rope_interleaved=False, tie_word_embeddings=True, use_cache=True, vocab_size=96, **SHAPE)
STEP, LR, NT_SEQ = 1600, 3e-3, 32
# Small identity settings so train() runs in seconds on CPU.
OVERRIDES = dict(seq=16, micro_batch=2, accum=1, fused_adamw=False, compile=False, eval_every_tokens=0)


def nanotron_names(mc):
    names = [cn.EMBED]
    for i in range(mc["num_hidden_layers"]):
        p = f"model.decoder.{i}.pp_block."
        names += [p + s for s in ("input_layernorm.weight", "attn.qkv_proj.weight", "attn.o_proj.weight",
                                  "post_attention_layernorm.weight", "mlp.gate_up_proj.weight",
                                  "mlp.down_proj.weight")]
    return names + [cn.FINAL_NORM]


def nanotron_shape(name, mc):
    h, hd = mc["hidden_size"], mc["hidden_size"] // mc["num_attention_heads"]
    if name == cn.EMBED:
        return (mc["vocab_size"], h)
    if name.endswith("layernorm.weight") or name == cn.FINAL_NORM:
        return (h,)
    if name.endswith("qkv_proj.weight"):
        return ((mc["num_attention_heads"] + 2 * mc["num_key_value_heads"]) * hd, h)
    if name.endswith("o_proj.weight"):
        return (h, h)
    if name.endswith("gate_up_proj.weight"):
        return (2 * mc["intermediate_size"], h)
    return (h, mc["intermediate_size"])  # down_proj


def write_nanotron(folder, mc=MC, step=STEP, lr=LR, seed=0, with_optimizer=True, corrupt_master=False):
    """A tiny nanotron checkpoint in the documented layout; returns {master, exp_avg, exp_avg_sq} by nanotron name."""
    from safetensors.torch import save_file
    folder = Path(folder)
    g = torch.Generator().manual_seed(seed)
    names = nanotron_names(mc)
    shapes = [nanotron_shape(n, mc) for n in names]
    flat = torch.empty(sum(math.prod(s) for s in shapes), dtype=torch.float32)
    master, offset = {}, 0
    for name, shape in zip(names, shapes):
        n = math.prod(shape)
        view = flat[offset:offset + n].view(shape)
        if len(shape) == 1:
            view.copy_(1.0 + 0.1 * torch.randn(shape, generator=g))
        else:
            view.copy_(0.08 * torch.randn(shape, generator=g))
        master[name], offset = view, offset + n
    for name in names:
        parts = name.split(".")[:-1]
        sharded = not (name.endswith("layernorm.weight") or name == cn.FINAL_NORM)
        fname = "model_weight_pp-rank-0-of-1_tp-rank-0-of-1.safetensors" if sharded else "model_weight.safetensors"
        target = folder.joinpath("model", *parts, fname)
        target.parent.mkdir(parents=True, exist_ok=True)
        meta = {"version": "1.4", "unsharded_shape": str(tuple(master[name].shape))} if sharded else {}
        save_file({"data": master[name].to(torch.bfloat16).contiguous()}, str(target), metadata=meta)
    moments = {"master": {n: master[n].clone() for n in names},
               "exp_avg": {n: 1e-4 * torch.randn(master[n].shape, generator=g) for n in names},
               "exp_avg_sq": {n: 1e-8 * torch.rand(master[n].shape, generator=g) for n in names}}
    if corrupt_master:  # make the fp32 masters disagree with the saved bf16 weights
        master[names[2]].add_(0.5)
    (folder / "model_config.json").write_text(json.dumps(mc))
    (folder / "checkpoint_metadata.json").write_text(json.dumps({
        "custom_metas": None, "dp": 64, "tp": 1, "version": "1.4",
        "metas": {"consumed_train_samples": step * 512, "last_stage_idx": 0, "last_train_step": step,
                  "data_stages": [{"consumed_train_samples": step * 512, "name": "stable", "start_training_step": 1}]}}))
    (folder / "config.yaml").write_text(
        "optimizer:\n  clip_grad: 1.0\n  weight_decay: 0.01\n  learning_rate_scheduler:\n"
        f"    learning_rate: {lr}\n    lr_decay_starting_step: {step}\n    lr_decay_steps: {step // 4}\n"
        "    lr_decay_style: linear\n    lr_warmup_steps: 20\n    lr_warmup_style: linear\n    min_decay_lr: 0\n"
        "parallelism:\n  dp: 64\n  pp: 1\n  tp: 1\n"
        f"tokens:\n  micro_batch_size: 8\n  sequence_length: {NT_SEQ}\n  train_steps: {step + step // 4}\n")
    (folder / "lr_scheduler").mkdir()
    torch.save({"base_lrs": [lr] * len(names), "last_epoch": step, "_step_count": step + 1, "verbose": False,
                "_get_lr_called_within_step": False, "_last_lr": [lr] * len(names),
                "lr_lambdas": [{}] * len(names)}, folder / "lr_scheduler" / "lr_scheduler.pt")
    (folder / "random").mkdir()
    torch.save({"placeholder": torch.zeros(1)}, folder / "random" / "tp-0-of-1_dp-0-of-64_pp-0-of-1.pt")
    (folder / "optimizer").mkdir()
    (folder / "optimizer" / "optimizer_config.json").write_text(json.dumps({"type": "OptimizerFromGradientAccumulator"}))
    if with_optimizer:
        group = {"lr": lr, "weight_decay": 0.01, "betas": (0.9, 0.95), "eps": 1e-8, "amsgrad": False,
                 "foreach": None, "maximize": False, "capturable": False, "differentiable": False, "fused": True,
                 "initial_lr": lr}
        torch.save({"state": {i: {"step": torch.tensor(float(step)), "exp_avg": moments["exp_avg"][n],
                                  "exp_avg_sq": moments["exp_avg_sq"][n]} for i, n in enumerate(names)},
                    "param_groups": [{**group, "params": [i]} for i in range(len(names))],
                    "names": dict(enumerate(names)), "gradient_accumulator": dict(master)},
                   folder / "optimizer" / cn.OPTIMIZER_FILE)
    return moments


def hand_split(nt, mc=MC):
    """HF-named tensors written out by hand (independent of cn.layout)."""
    hd = mc["hidden_size"] // mc["num_attention_heads"]
    q, kv, inter = mc["num_attention_heads"] * hd, mc["num_key_value_heads"] * hd, mc["intermediate_size"]
    out = {"model.embed_tokens.weight": nt[cn.EMBED], "model.norm.weight": nt[cn.FINAL_NORM]}
    for i in range(mc["num_hidden_layers"]):
        p, h = f"model.decoder.{i}.pp_block.", f"model.layers.{i}."
        qkv, gu = nt[p + "attn.qkv_proj.weight"], nt[p + "mlp.gate_up_proj.weight"]
        out[h + "self_attn.q_proj.weight"] = qkv[:q]
        out[h + "self_attn.k_proj.weight"] = qkv[q:q + kv]
        out[h + "self_attn.v_proj.weight"] = qkv[q + kv:]
        out[h + "self_attn.o_proj.weight"] = nt[p + "attn.o_proj.weight"]
        out[h + "mlp.gate_proj.weight"] = gu[:inter]
        out[h + "mlp.up_proj.weight"] = gu[inter:]
        out[h + "mlp.down_proj.weight"] = nt[p + "mlp.down_proj.weight"]
        out[h + "input_layernorm.weight"] = nt[p + "input_layernorm.weight"]
        out[h + "post_attention_layernorm.weight"] = nt[p + "post_attention_layernorm.weight"]
    return {k: v.float() for k, v in out.items()}


class TrackSBase(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        patcher = mock.patch.dict(pretrain.SHAPES, {"tiny_gqa": dict(SHAPE)})
        patcher.start()
        self.addCleanup(patcher.stop)
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(__import__("shutil").rmtree, self.tmp, ignore_errors=True)
        self.nt = self.tmp / "135M" / "pre-decay"
        self.nt.mkdir(parents=True)

    def convert(self, optimizer="auto", **kw):
        return cn.convert(self.nt, self.tmp / "out", optimizer=optimizer, overrides=dict(OVERRIDES),
                          target_device="cpu", **kw)


class TestReadLayout(TrackSBase):
    def test_reads_documented_layout(self):
        write_nanotron(self.nt)
        info = cn.read_checkpoint(self.nt)
        self.assertEqual(sorted(info["weights"]), sorted(nanotron_names(MC)))
        self.assertEqual(info["weights"][cn.EMBED].dtype, torch.bfloat16)
        self.assertEqual(info["step"], STEP)
        self.assertEqual(info["tokens"], STEP * 512 * NT_SEQ)
        self.assertEqual(cn.peak_lr_of(info), (LR, "lr_scheduler/lr_scheduler.pt _last_lr"))
        self.assertAlmostEqual(info["lr"]["config_yaml"], LR)  # decay starts at this step: still the peak
        self.assertAlmostEqual(cn.nanotron_lr(STEP + STEP // 8, info["train_config"]["optimizer"]
                                              ["learning_rate_scheduler"]), LR / 2)
        clean, problems, stats, moments = cn.check_optimizer(info)
        self.assertTrue(clean, problems)
        self.assertEqual(stats["adam_step"], [float(STEP)])
        self.assertEqual(stats["master_bf16_match_min_fraction"], 1.0)
        self.assertEqual(stats["param_groups"], len(nanotron_names(MC)))
        self.assertEqual(cn.shape_name(MC), "tiny_gqa")

    def test_refuses_tensor_parallel_shards(self):
        write_nanotron(self.nt)
        f = next(self.nt.rglob("model_weight_pp-rank-0-of-1_tp-rank-0-of-1.safetensors"))
        f.rename(f.with_name("model_weight_pp-rank-0-of-1_tp-rank-0-of-2.safetensors"))
        with self.assertRaises(SystemExit):
            cn.read_weights(self.nt)


class TestConvertHF(TrackSBase):
    def test_hf_dir_loads_and_matches_reference(self):
        moments = write_nanotron(self.nt)
        report = self.convert()
        model, cfg = load_model(self.tmp / "out" / "hf")
        self.assertIsNone(cfg)
        self.assertEqual(model.config.rms_norm_eps, MC["rms_norm_eps"])
        self.assertEqual(model.config.num_key_value_heads, 2)
        ids = torch.randint(0, MC["vocab_size"], (2, 12), generator=torch.Generator().manual_seed(1))
        with torch.no_grad():
            got = model(input_ids=ids).logits
            # Hand-built reference: the same HF class, weights assigned by an independent split.
            from transformers import LlamaForCausalLM
            ref = LlamaForCausalLM(cn.hf_config(MC)).eval()
            for name, param in ref.named_parameters():
                param.copy_(hand_split(moments["master"])[name])
            want = ref(input_ids=ids).logits
            independent = cn.reference_forward(moments["master"], MC, ids)
        self.assertTrue(torch.equal(got, want), float((got - want).abs().max()))
        self.assertLess(float((got - independent).abs().max()), 1e-4)
        self.assertEqual(report["weights_source"], "fp32 master weights (optimizer gradient_accumulator)")

    def test_reference_forward_detects_wrong_split(self):
        moments = write_nanotron(self.nt)
        self.convert()
        model, _ = load_model(self.tmp / "out" / "hf")
        swapped = {**moments["master"]}
        gu = swapped["model.decoder.0.pp_block.mlp.gate_up_proj.weight"]
        swapped["model.decoder.0.pp_block.mlp.gate_up_proj.weight"] = torch.cat([gu[128:], gu[:128]])
        ids = torch.randint(0, MC["vocab_size"], (1, 8), generator=torch.Generator().manual_seed(2))
        with torch.no_grad():
            diff = float((model(input_ids=ids).logits - cn.reference_forward(swapped, MC, ids)).abs().max())
        self.assertGreater(diff, 1e-2)


class TestCkpt(TrackSBase):
    def test_ckpt_resumes_and_branches(self):
        write_nanotron(self.nt)
        report = self.convert()
        cfg = dict(report["config"])
        tokens_per_step = cfg["micro_batch"] * cfg["accum"] * cfg["seq"]
        self.assertEqual(cfg["warmup_tokens"], cn.REWARM_STEPS * tokens_per_step)
        self.assertEqual(cfg["peak_lr"], LR)
        self.assertEqual(cfg["weight_decay"], 0.01)
        blob = torch.load(self.tmp / "out" / "ckpt" / "ckpt.pt", map_location="cpu", weights_only=False)
        self.assertEqual(set(blob) - {"source"}, {"model", "opt", "scaler", "config", "step", "tokens", "nonfinite",
                                                   "segments"})
        self.assertEqual(blob["source"]["peak_lr_source"], "lr_scheduler/lr_scheduler.pt _last_lr")
        self.assertEqual(set(cfg) - {"data_id"}, set(pretrain.default_config()))
        run = self.tmp / "rewarm"
        summary = pretrain.train({**cfg, "total_tokens": 10 * tokens_per_step}, run,
                                 resume_from=[self.tmp / "out" / "ckpt"], max_steps_this_segment=2,
                                 device="cpu", log_every=0)
        self.assertEqual((summary["step"], summary["resumed_from_step"]), (2, 0))
        with (run / "train_log.csv").open() as f:
            rows = list(__import__("csv").DictReader(f))
        self.assertEqual([float(r["lr"]) for r in rows], [0.0, LR / cn.REWARM_STEPS])  # the 200-step re-warm
        self.assertTrue(all(math.isfinite(float(r["loss"])) for r in rows))
        branch = pretrain.train({**cfg, "total_tokens": 4 * tokens_per_step, "decay_start_tokens": 2 * tokens_per_step},
                                self.tmp / "branch", init_from=[self.tmp / "out" / "ckpt"], device="cpu", log_every=0)
        self.assertEqual(branch["step"], 4)
        self.assertTrue(branch["finished"])

    def test_ckpt_weights_load_like_a_training_checkpoint(self):
        moments = write_nanotron(self.nt)
        report = self.convert()
        model, cfg = load_model(self.tmp / "out" / "ckpt" / "ckpt.pt")
        self.assertEqual(cfg, report["config"])
        hf = hand_split(moments["master"])
        for name, param in model.named_parameters():
            self.assertTrue(torch.equal(param.detach(), hf[name]), name)
        self.assertEqual(report["rms_norm_eps"]["checkpoint"], 1e-5)
        self.assertEqual(report["rms_norm_eps"]["match"], model.config.rms_norm_eps == 1e-5)

    def test_moments_on_the_right_parameters(self):
        moments = write_nanotron(self.nt)
        report = self.convert(optimizer="carry")
        self.assertEqual(report["optimizer"]["used"], "carry")
        blob = torch.load(self.tmp / "out" / "ckpt" / "ckpt.pt", map_location="cpu", weights_only=False)
        model = pretrain.build_model(blob["config"])
        decay, no_decay = [], []
        for _, param in model.named_parameters():
            (decay if param.dim() >= 2 else no_decay).append(param)
        opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.01}, {"params": no_decay, "weight_decay": 0.0}],
                                lr=LR, betas=(0.9, 0.95))
        opt.load_state_dict(blob["opt"])
        avg, sq = hand_split(moments["exp_avg"]), hand_split(moments["exp_avg_sq"])
        for name, param in model.named_parameters():
            state = opt.state[param]
            self.assertTrue(torch.equal(state["exp_avg"], avg[name]), name)
            self.assertTrue(torch.equal(state["exp_avg_sq"], sq[name]), name)
            self.assertEqual(float(state["step"]), float(STEP))
        self.assertEqual([g["weight_decay"] for g in opt.param_groups], [0.01, 0.0])
        self.assertEqual([g["fused"] for g in blob["opt"]["param_groups"]], [False, False])

    def test_fresh_state_when_masters_disagree(self):
        write_nanotron(self.nt, corrupt_master=True)
        with self.assertRaises(SystemExit):
            self.convert(optimizer="carry")
        report = self.convert(optimizer="auto")
        self.assertEqual(report["optimizer"]["used"], "fresh")
        self.assertFalse(report["optimizer"]["clean"])
        self.assertTrue(any("bf16(master)" in p for p in report["optimizer"]["problems"]))
        self.assertEqual(report["weights_source"], "bf16 model weights, upcast to fp32")
        blob = torch.load(self.tmp / "out" / "ckpt" / "ckpt.pt", map_location="cpu", weights_only=False)
        self.assertEqual(blob["opt"]["state"], {})
        self.assertEqual(blob["source"]["optimizer"], "fresh AdamW state")

    def test_fresh_without_optimizer_file(self):
        write_nanotron(self.nt, with_optimizer=False)
        report = self.convert(optimizer="fresh")
        self.assertEqual(report["optimizer"]["used"], "fresh")
        summary = pretrain.train({**report["config"], "total_tokens": 64}, self.tmp / "run",
                                 init_from=[self.tmp / "out" / "ckpt"], max_steps_this_segment=1, device="cpu",
                                 log_every=0)
        self.assertEqual(summary["step"], 1)

    def test_manifest_sets_data_id(self):
        write_nanotron(self.nt)
        manifest = Path(__file__).resolve().parents[1] / "results/stage1/S-manifest.json"
        report = self.convert(manifest=manifest)
        data_dir = self.tmp / "data" / "S" / "train"
        data_dir.mkdir(parents=True)
        (data_dir.parent / "manifest.json").write_text(manifest.read_text())
        self.assertEqual(report["config"]["data_id"], pretrain.data_id(data_dir))
        self.assertIsNotNone(report["config"]["data_id"])


class TestJobHelpers(TrackSBase):
    def test_layout_check_prefers_true_layout(self):
        moments = write_nanotron(self.nt)
        converted = cn.to_hf(moments["master"], MC)
        g = torch.Generator().manual_seed(5)
        nearby = {k: v + 0.02 * torch.randn(v.shape, generator=g) for k, v in converted.items()}
        result = convert_job.layout_check(converted, nearby, MC)
        self.assertTrue(result["ok"], result)
        wrong = dict(converted)
        for i in range(MC["num_hidden_layers"]):
            p = f"model.layers.{i}.mlp."
            wrong[p + "gate_proj.weight"], wrong[p + "up_proj.weight"] = converted[p + "up_proj.weight"], \
                converted[p + "gate_proj.weight"]
        self.assertFalse(convert_job.layout_check(wrong, nearby, MC)["ok"])

    def test_paired_gap(self):
        gap = convert_job.paired_gap([3.0, 3.1, 3.2, 3.05], [2.9, 3.0, 3.1, 2.96])
        self.assertAlmostEqual(gap["mean"], 0.0975, places=6)
        self.assertGreater(gap["z"], 3)

    def test_find_val_dir_and_hashes(self):
        root = self.tmp / "input" / "notebooks" / "gvivek008" / "cooldown-phase1-s1-data-s" / "data" / "S"
        (root / "val_mix").mkdir(parents=True)
        shard = root / "val_mix" / "tasks_000.bin"
        shard.write_bytes(b"\x01\x00" * 8)
        manifest = {"files": [{"file": "S/val_mix/tasks_000.bin", "sha256": convert_job.sha256(shard)}]}
        self.assertEqual(convert_job.find_val_dir(self.tmp / "input"), root / "val_mix")
        self.assertEqual(convert_job.verify_shards(root / "val_mix", manifest)["mismatched"], [])
        with self.assertRaises(SystemExit):
            convert_job.find_val_dir(self.tmp / "empty")

    def test_job_end_to_end_with_stub_downloads(self):
        """main() on a synthetic mount and stub Hub downloads: every step runs and the conversion gates pass."""
        import numpy as np
        from transformers import LlamaForCausalLM
        moments = write_nanotron(self.nt)
        final_dir = self.nt.parent / "final"
        final_dir.mkdir()
        final_moments = write_nanotron(final_dir, seed=7, with_optimizer=False)
        val = self.tmp / "input" / "cooldown-phase1-s1-data-s" / "data" / "S" / "val_mix"
        val.mkdir(parents=True)
        shard = val / "tasks_000.bin"
        np.random.default_rng(0).integers(0, MC["vocab_size"], 4000).astype(np.uint16).tofile(shard)
        manifest = self.tmp / "S-manifest.json"
        manifest.write_text(json.dumps({"files": [{"file": "S/val_mix/tasks_000.bin", "sha256": convert_job.sha256(shard)},
                                                  {"file": "S/train/tasks_000.bin", "sha256": "0" * 64}]}))

        def hub_model(state, noise=0.0, seed=0):
            model = LlamaForCausalLM(cn.hf_config(MC)).eval()
            g = torch.Generator().manual_seed(seed)
            with torch.no_grad():
                for name, param in model.named_parameters():
                    param.copy_(state[name] + noise * torch.randn(param.shape, generator=g))
            return model

        real_load = __import__("train.load", fromlist=["load_model"]).load_model
        hub = {convert_job.FINAL[0]: lambda: hub_model(hand_split({k: v.to(torch.bfloat16) for k, v in
                                                                    final_moments["master"].items()})),
               convert_job.INTERMEDIATE: lambda: hub_model(hand_split(moments["master"]), 0.01, 3)}

        def fake_load(path, device="cpu", dtype=None, revision=None):
            return (hub[path](), None) if path in hub else real_load(path, device, dtype, revision)

        with mock.patch.object(convert_job, "MANIFEST", manifest), \
                mock.patch("huggingface_hub.snapshot_download", return_value=str(self.tmp)), \
                mock.patch("train.load.load_model", side_effect=fake_load):
            with contextlib.redirect_stdout(io.StringIO()):
                code = convert_job.main(["--input", str(self.tmp / "input"), "--out", str(self.tmp / "working"),
                                         "--batches", "3", "--micro_batch", "2", "--seq", "16",
                                         "--overrides", json.dumps(OVERRIDES)])
        report = json.loads((self.tmp / "working" / "convert_report.json").read_text())
        gates = report["gates"]
        for gate in ("val_shards_match_manifest", "logits_match_reference", "layout_matches_intermediate"):
            self.assertTrue(gates[gate], gate)
        self.assertEqual(report["nanotron_final_vs_hf_final"]["identical_tensors"],
                         report["nanotron_final_vs_hf_final"]["tensors"])
        self.assertEqual(set(report["eval"]["losses"]), {"pre_decay", "final", "step_1440000", "step_1680000",
                                                         "pre_decay_via_ckpt_build_model", "nanotron_final"})
        self.assertEqual(report["eval"]["predicted_tokens"], 3 * 2 * 15)
        self.assertEqual(code, 0 if report["ok"] else 1)
        self.assertTrue((self.tmp / "working" / "track_s" / "ckpt" / "ckpt.pt").exists())

    def test_push_command_documented(self):
        doc = convert_job.__doc__
        for part in ("kaggle_harness/push_job.py", "--account second", "--cpu", "--job tracks_s.convert_job",
                     "--sources gvivek008/cooldown-phase1-s1-data-s"):
            self.assertIn(part, doc)


if __name__ == "__main__":
    unittest.main()
