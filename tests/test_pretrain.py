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


if __name__ == "__main__":
    unittest.main()
