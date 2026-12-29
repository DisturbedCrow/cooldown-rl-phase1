import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from train import pretrain


def tiny(**overrides):
    base = dict(shape="tiny", vocab_size=256, seq=32, micro_batch=2, accum=2,
                peak_lr=1e-3, warmup_tokens=128, total_tokens=6 * 2 * 2 * 32)
    base.update(overrides)
    return pretrain.default_config(**base)


class ScheduleTest(unittest.TestCase):
    def test_arms_share_one_schedule_function(self):
        cfg = tiny(warmup_tokens=100, total_tokens=1000)
        self.assertAlmostEqual(pretrain.lr_at(50, cfg), 5e-4)
        self.assertEqual(pretrain.lr_at(999, cfg), 1e-3)
        cooldown = tiny(warmup_tokens=0, total_tokens=1000, decay_start_tokens=0)
        self.assertAlmostEqual(pretrain.lr_at(500, cooldown), 5e-4)
        self.assertAlmostEqual(pretrain.lr_at(1000, cooldown), 0.0)
        late = tiny(warmup_tokens=0, total_tokens=1000, decay_start_tokens=750)
        self.assertEqual(pretrain.lr_at(749, late), 1e-3)
        self.assertAlmostEqual(pretrain.lr_at(875, late), 5e-4)
        floor = tiny(warmup_tokens=0, total_tokens=1000, decay_start_tokens=0, decay_floor=0.1)
        self.assertAlmostEqual(pretrain.lr_at(1000, floor), 1e-4)
        sqrt = tiny(warmup_tokens=0, total_tokens=1000, decay_start_tokens=0, decay_shape="1-sqrt")
        self.assertAlmostEqual(pretrain.lr_at(250, sqrt), 5e-4)


class ResumeTest(unittest.TestCase):
    def test_two_segments_match_one_uninterrupted_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            whole = pretrain.train(tiny(), root / "whole", device="cpu")
            first = pretrain.train(tiny(), root / "seg1", max_steps_this_segment=3, device="cpu")
            second = pretrain.train(tiny(), root / "seg2", resume_from=[root / "seg1"], device="cpu")
            self.assertEqual((first["step"], first["finished"]), (3, False))
            self.assertEqual(second["resumed_from_step"], 3)
            self.assertEqual((second["step"], second["finished"], second["segments"]), (6, True, 2))
            self.assertAlmostEqual(whole["last_loss"], second["last_loss"], places=5)
            a = torch.load(root / "whole/ckpt.pt", weights_only=False)["model"]
            b = torch.load(root / "seg2/ckpt.pt", weights_only=False)["model"]
            for key in a:
                self.assertTrue(torch.allclose(a[key], b[key], atol=1e-6), key)
            rows = (root / "seg2/train_log.csv").read_text().strip().splitlines()
            self.assertEqual(len(rows), 1 + 6)
            self.assertEqual(json.loads((root / "seg2/ckpt.json").read_text())["tokens"], tiny()["total_tokens"])

    def test_refuses_a_parent_with_another_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pretrain.train(tiny(), root / "seg1", max_steps_this_segment=1, device="cpu")
            with self.assertRaises(SystemExit):
                pretrain.train(tiny(peak_lr=2e-3), root / "seg2", resume_from=[root / "seg1"], device="cpu")

    def test_memmap_stream_is_addressed_by_step(self):
        with tempfile.TemporaryDirectory() as tmp:
            np.arange(5000, dtype=np.uint16).tofile(Path(tmp) / "shard0.bin")
            one = pretrain.TokenStream(tmp, 256, 32, seed=7)
            two = pretrain.TokenStream(tmp, 256, 32, seed=7)
            self.assertTrue(torch.equal(one.batch(11, 4), two.batch(11, 4)))
            self.assertFalse(torch.equal(one.batch(11, 4), one.batch(12, 4)))
            row = one.batch(3, 1)[0]
            self.assertTrue(torch.equal(row, torch.arange(int(row[0]), int(row[0]) + 32)))


def write_data(root, n=20000):
    for split in ("train", "val_mix", "val_fwe"):
        (root / "N" / split).mkdir(parents=True)
        (np.arange(n, dtype=np.uint16) % 256).tofile(root / "N" / split / "x_000.bin")
    (root / "N/manifest.json").write_text(json.dumps({"files": [{"file": "N/train/x_000.bin", "sha256": "abc"}]}))
    return root / "N"


class BranchTest(unittest.TestCase):
    def test_branches_differ_only_in_schedule(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = write_data(root / "data")
            evals = {"val_mix": str(data / "val_mix"), "val_fwe": str(data / "val_fwe")}
            stable_cfg = tiny(total_tokens=4 * 128, data_dir=str(data / "train"), eval_dirs=evals,
                              eval_every_tokens=256, eval_batches=2)
            stable = pretrain.train(stable_cfg, root / "stable", device="cpu")
            self.assertTrue(stable["finished"])
            evals_logged = [json.loads(l) for l in (root / "stable/eval.jsonl").read_text().splitlines()]
            self.assertEqual([e["tokens"] for e in evals_logged], [0, 256, 512, 512])
            self.assertTrue(all({"val_mix", "val_fwe"} <= set(e) for e in evals_logged))
            T = 4 * 128
            arms = {"B": dict(decay_start_tokens=512), "C": dict(snapshot_tokens=[640, 768, 1024])}
            out = {}
            for name, extra in arms.items():
                cfg = {**stable_cfg, "total_tokens": 512 + T, **extra}
                out[name] = pretrain.train(cfg, root / name, init_from=[root / "stable"], device="cpu")
                self.assertEqual(out[name]["branched_from"], str(root / "stable/ckpt.pt"))
                self.assertEqual((out[name]["step"], out[name]["steps_this_segment"]), (8, 4))
            b_log = (root / "B/train_log.csv").read_text().splitlines()[1:]
            c_log = (root / "C/train_log.csv").read_text().splitlines()[1:]
            # Same first branch batch and weights, so the same first loss; then the LRs part.
            self.assertEqual(b_log[0].split(",")[3], c_log[0].split(",")[3])
            self.assertAlmostEqual(float(b_log[-1].split(",")[2]), 1e-3 * (1 - 3 / 4))
            self.assertEqual(float(c_log[-1].split(",")[2]), 1e-3)
            snaps = sorted(p.name for p in (root / "C/snapshots").iterdir())
            self.assertEqual(snaps, ["tokens_000000000640.pt", "tokens_000000000768.pt", "tokens_000000001024.pt"])

            with self.assertRaises(SystemExit):
                pretrain.train({**stable_cfg, "total_tokens": 1024, "weight_decay": 0.0}, root / "bad",
                               init_from=[root / "stable"], device="cpu")
            # A second segment of a branch resumes the branch, not the stable checkpoint.
            seg = pretrain.train({**stable_cfg, "total_tokens": 1024 + 128, "decay_start_tokens": 512},
                                 root / "B2", resume_from=[root / "B"], init_from=[root / "stable"], device="cpu")
            self.assertEqual((seg["resumed_from_step"], seg["step"], seg["branched_from"]), (8, 9, None))

    def test_branch_restarted_before_its_first_checkpoint_drops_the_lost_attempts_evals(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = write_data(root / "data")
            evals = {"val_mix": str(data / "val_mix"), "val_fwe": str(data / "val_fwe")}
            stable_cfg = tiny(total_tokens=4 * 128, data_dir=str(data / "train"), eval_dirs=evals,
                              eval_every_tokens=256, eval_batches=2)
            pretrain.train(stable_cfg, root / "stable", device="cpu")
            (root / "C").mkdir()
            (root / "C/eval.jsonl").write_text('{"step": 4, "tokens": 512, "lost": true}\n')  # evicted, no ckpt
            cfg = {**stable_cfg, "total_tokens": 1024}
            pretrain.train(cfg, root / "C", resume_from=[root / "C"], init_from=[root / "stable"], device="cpu")
            self.assertTrue((root / "C/eval.discarded-1.jsonl").exists())
            self.assertNotIn("lost", (root / "C/eval.jsonl").read_text())
            stable_rows = len((root / "stable/train_log.csv").read_text().splitlines())
            self.assertEqual(len((root / "C/train_log.csv").read_text().splitlines()), stable_rows + 4,
                             "the branch log still holds its parent's rows")
            pretrain.train({**cfg, "total_tokens": 1280}, root / "C", resume_from=[root / "C"],
                           init_from=[root / "stable"], device="cpu")  # a resume of the branch keeps its evals
            self.assertFalse((root / "C/eval.discarded-2.jsonl").exists())

    def test_final_eval_reads_the_whole_eval_set(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = write_data(root / "data", n=2000)  # 2000 tokens: 62 windows of 32
            evals = {"val_mix": str(data / "val_mix")}
            cfg = tiny(total_tokens=2 * 128, data_dir=str(data / "train"), eval_dirs=evals,
                       eval_every_tokens=128, eval_batches=2)
            pretrain.train(cfg, root / "run", device="cpu")
            lines = [json.loads(l) for l in (root / "run/eval.jsonl").read_text().splitlines()]
            periodic, final = [l for l in lines if not l.get("final")], lines[-1]
            self.assertTrue(final["final"] and final["full"])
            windows = 2000 // 32
            self.assertEqual(final["val_mix_batches"], (windows + 1) // 2)
            self.assertGreater(final["val_mix_batches"], cfg["eval_batches"])
            self.assertEqual(final["val_mix_tokens"], windows * 31, "each 32-token window predicts 31 tokens")
            self.assertTrue(all("full" not in l for l in periodic))
            # final_eval_batches caps the pass and is not part of the run identity.
            capped = pretrain.train({**cfg, "final_eval_batches": 3}, root / "capped", device="cpu")
            last = json.loads((root / "capped/eval.jsonl").read_text().splitlines()[-1])
            self.assertEqual(last["val_mix_batches"], 3)
            self.assertEqual(pretrain.identity(cfg), pretrain.identity({**cfg, "final_eval_batches": 3}))
            self.assertTrue(capped["finished"])

    def test_run_pair_finds_inputs_by_name(self):
        from train import run_pair
        with tempfile.TemporaryDirectory() as tmp:
            inputs = Path(tmp) / "input"
            write_data(inputs / "data-kernel/data")
            (inputs / "stable-kernel/n-s0-stable").mkdir(parents=True)
            (inputs / "stable-kernel/n-s0-stable/ckpt.pt").write_bytes(b"x")
            job = {"name": "n-s0-B", "track": "N", "init_from": "n-s0-stable", "config": {"seed": 0}}
            cfg, resume, init = run_pair.resolve(job, inputs)
            self.assertTrue(cfg["data_dir"].endswith("data/N/train"))
            self.assertEqual(sorted(cfg["eval_dirs"]), ["val_fwe", "val_mix"])
            self.assertEqual((resume, len(init)), ([], 1))
            with self.assertRaises(SystemExit):
                run_pair.resolve({**job, "init_from": "missing"}, inputs)
            # Staging copies the data folder once to local disk and points the job at the copy.
            staged_cfg, _, _ = run_pair.resolve(job, inputs, Path(tmp) / "local")
            self.assertEqual(staged_cfg["data_dir"], str(Path(tmp) / "local/N/train"))
            self.assertTrue((Path(tmp) / "local/N/manifest.json").exists())
            again, _, _ = run_pair.resolve(job, inputs, Path(tmp) / "local")
            self.assertEqual(again["data_dir"], staged_cfg["data_dir"])
            self.assertEqual(pretrain.data_id(staged_cfg["data_dir"]), pretrain.data_id(cfg["data_dir"]))


class FreshStartLogTest(unittest.TestCase):
    """A fresh start (no checkpoint to resume) moves an earlier, never-checkpointed attempt's logs aside."""

    def test_stale_rows_moved_aside(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "run"
            out.mkdir()
            (out / "train_log.csv").write_text("step,loss\n1,9.0\n2,0.1\n")  # a lost attempt's rows
            (out / "eval.jsonl").write_text('{"step": 0}\n')
            pretrain.train(tiny(), out, max_steps_this_segment=2, device="cpu")
            self.assertEqual((out / "train_log.discarded-1.csv").read_text(), "step,loss\n1,9.0\n2,0.1\n")
            self.assertTrue((out / "eval.discarded-1.jsonl").exists())
            rows = (out / "train_log.csv").read_text().splitlines()
            self.assertTrue(rows[0].startswith("step,"))
            self.assertEqual([r.split(",")[0] for r in rows[1:]], ["1", "2"])
            pretrain.train(tiny(), out, resume_from=[out], max_steps_this_segment=1, device="cpu")  # a resume appends
            self.assertEqual(len((out / "train_log.csv").read_text().splitlines()), 4)
            self.assertFalse((out / "train_log.discarded-2.csv").exists())

    def test_nul_padding_from_an_unclean_shutdown_is_removed_on_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "run"
            pretrain.train(tiny(), out, max_steps_this_segment=2, device="cpu")
            with (out / "train_log.csv").open("ab") as fh:
                fh.write(b"\x00" * 40)  # the eviction's zero-filled tail; the resumed run appends after it
            pretrain.train(tiny(), out, resume_from=[out], max_steps_this_segment=1, device="cpu")
            raw = (out / "train_log.csv").read_bytes()
            self.assertNotIn(b"\x00", raw)
            self.assertEqual([r.split(",")[0] for r in raw.decode().splitlines()[1:]], ["1", "2", "3"])


if __name__ == "__main__":
    unittest.main()


class PreflightPretrainTest(unittest.TestCase):
    def test_resume_with_raised_total_tokens_equals_one_uninterrupted_run(self):
        # Prompt §2.3: the seed-0 stable run continues the seed-0 sweep run by raising total_tokens.
        step_tokens = 2 * 2 * 32
        x = 60 * step_tokens
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            whole = pretrain.train(tiny(total_tokens=2 * x), root / "whole", device="cpu", log_every=0)
            first = pretrain.train(tiny(total_tokens=x), root / "sweep", device="cpu", log_every=0)
            self.assertEqual((first["step"], first["finished"]), (60, True))
            second = pretrain.train(tiny(total_tokens=2 * x), root / "sweep", resume_from=[root / "sweep"],
                                    device="cpu", log_every=0)
            self.assertEqual((second["resumed_from_step"], second["step"], second["finished"]), (60, 120, True))
            a = torch.load(root / "whole/ckpt.pt", weights_only=False)
            b = torch.load(root / "sweep/ckpt.pt", weights_only=False)
            for key in a["model"]:
                self.assertTrue(torch.allclose(a["model"][key], b["model"][key], atol=1e-6), key)
            self.assertEqual(a["tokens"], b["tokens"])
            rows = (root / "sweep/train_log.csv").read_text().strip().splitlines()
            self.assertEqual(len(rows), 1 + 120, "one log row per step across both segments")

    def test_log_columns_and_progress_line(self):
        with tempfile.TemporaryDirectory() as tmp:
            pretrain.train(tiny(), Path(tmp) / "run", device="cpu", log_every=0)
            header = (Path(tmp) / "run/train_log.csv").read_text().splitlines()[0].split(",")
            self.assertEqual(header, ["step", "tokens", "lr", "loss", "grad_norm", "tok_per_s", "mem_gb",
                                      "nonfinite", "time"])
        line = pretrain.progress_line(step=120, tokens=15_728_640, total_tokens=100_000_000, loss_ema=6.54321,
                                      loss=6.5, lr=2e-3, grad_norm=0.8123, tok_per_s=176_000, mem_gb=18.94,
                                      nonfinite=2, now=1798761600)
        self.assertEqual(line, "[2027-01-01T00:00:00Z] step=120 tokens=0.0157B loss_ema=6.5432 loss=6.5000 "
                               "lr=2.000e-03 grad_norm=0.812 tok_s=176,000 mem_gb=18.9 nonfinite=2 eta_min=8.0")

    def test_sigterm_ends_the_segment_cleanly(self):
        import subprocess
        import sys
        import time
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Path(tmp) / "cfg.json"
            cfg.write_text(json.dumps(dict(shape="tiny", vocab_size=256, seq=32, micro_batch=2, accum=2,
                                           peak_lr=1e-3, warmup_tokens=128, total_tokens=10 ** 9)))
            out = Path(tmp) / "run"
            proc = subprocess.Popen([sys.executable, "-m", "train.pretrain", "--config", str(cfg), "--out", str(out),
                                     "--log_every", "0"], cwd=Path(__file__).resolve().parents[1],
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            log = out / "train_log.csv"
            deadline = time.time() + 120
            while time.time() < deadline and (not log.exists() or len(log.read_text().splitlines()) < 5):
                time.sleep(0.2)
            proc.terminate()
            self.assertEqual(proc.wait(timeout=60), 0)
            segment = json.loads((out / "segment.json").read_text())
            self.assertFalse(segment["finished"])
            self.assertEqual(segment["stopped_by_signal"], 15)
            self.assertTrue((out / "ckpt.pt").exists())
            self.assertEqual(json.loads((out / "ckpt.json").read_text())["step"], segment["step"])


class FusedFlagTest(unittest.TestCase):
    def test_resume_sets_the_fused_flag_for_this_device(self):
        # Found on a Colab T4: a CPU-saved state resumed on CUDA with fused AdamW failed inside GradScaler.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = tiny(fused_adamw=True)
            pretrain.train(cfg, root / "run", max_steps_this_segment=1, device="cpu", log_every=0)
            ckpt = torch.load(root / "run/ckpt.pt", weights_only=False)
            for group in ckpt["opt"]["param_groups"]:
                group["fused"] = True  # as if saved for a CUDA target
            torch.save(ckpt, root / "run/ckpt.pt")
            seg = pretrain.train(cfg, root / "run", resume_from=[root / "run"], device="cpu", log_every=0)
            self.assertTrue(seg["finished"])
            groups = torch.load(root / "run/ckpt.pt", weights_only=False)["opt"]["param_groups"]
            self.assertEqual({g["fused"] for g in groups}, {False}, "the flag follows this device (CPU: no AMP)")


class ChunkedEvalTest(unittest.TestCase):
    def test_chunked_loss_equals_the_whole_batch_loss(self):
        # Evals run EVAL_ROWS rows per forward (a 24 GB 4090 OOM'd on 32 x 1024 x 49,152 fp32 logits); the value must
        # not change, so results stay comparable with runs evaluated before the change.
        torch.manual_seed(0)
        model = pretrain.build_model(tiny()).eval()
        for rows in (8, 20, 32):
            ids = torch.randint(0, 256, (rows, 32))
            with torch.no_grad():
                whole = float(model(input_ids=ids, labels=ids).loss)
                chunked = pretrain._chunked_loss(model, ids, use_amp=False)
            self.assertAlmostEqual(whole, chunked, places=5, msg=str(rows))
