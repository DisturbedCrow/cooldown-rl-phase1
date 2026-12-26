from pathlib import Path
import tempfile
import unittest

import torch

from train import pretrain
from train.load import load_model
from tests.test_pretrain import tiny


class LoadTest(unittest.TestCase):
    def test_checkpoint_snapshot_and_hf_dir_give_the_same_logits(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / "run"
            cfg = tiny(snapshot_tokens=[6 * 2 * 2 * 32])
            pretrain.train(cfg, run, device="cpu")
            ids = torch.randint(0, 256, (1, 16))
            a, cfg_a = load_model(run)
            b, cfg_b = load_model(next((run / "snapshots").glob("*.pt")))
            a.save_pretrained(Path(tmp) / "hf")
            c, cfg_c = load_model(Path(tmp) / "hf")
            self.assertEqual(cfg_a["shape"], "tiny")
            self.assertEqual(cfg_b["shape"], "tiny")
            self.assertIsNone(cfg_c)
            with torch.no_grad():
                la, lb, lc = (m(input_ids=ids).logits for m in (a, b, c))
            self.assertTrue(torch.allclose(la, lc, atol=1e-6))
            self.assertTrue(torch.allclose(la, lb, atol=1e-2))  # the snapshot is fp16


if __name__ == "__main__":
    unittest.main()
