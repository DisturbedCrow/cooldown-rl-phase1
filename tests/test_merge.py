import json
from pathlib import Path
import tempfile
import unittest

import torch

from train import merge, pretrain
from train.load import load_model
from tests.test_pretrain import tiny, write_data


class MergeTest(unittest.TestCase):
    def test_uniform_average_of_snapshots_is_an_hf_model_with_full_val(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = write_data(root / "data")
            evals = {"val_mix": str(data / "val_mix"), "val_fwe": str(data / "val_fwe")}
            cfg = tiny(total_tokens=6 * 128, data_dir=str(data / "train"), eval_dirs=evals, eval_batches=2,
                       snapshot_tokens=[384, 512, 640, 768])
            pretrain.train(cfg, root / "n-s0-C", device="cpu", log_every=0)
            paths = merge.snapshot_paths(root / "n-s0-C")
            self.assertEqual(len(paths), 4)
            record = merge.merge(root / "n-s0-C", root / "n-s0-D", k=3)
            self.assertEqual([Path(s).name for s in record["sources"]], [p.name for p in paths[-3:]])
            # The weights are the mean of the last three snapshots.
            states = [torch.load(p, weights_only=True) for p in paths[-3:]]
            model, cfg_d = load_model(root / "n-s0-D")
            self.assertIsNone(cfg_d)
            for name, value in model.state_dict().items():
                if name in states[0]:
                    expected = sum(s[name].float() for s in states) / 3
                    self.assertTrue(torch.allclose(value, expected, atol=1e-6), name)
            ev = json.loads((root / "n-s0-D/merge.json").read_text())["eval"]
            self.assertTrue(ev["full"])
            self.assertEqual(ev["val_mix_tokens"], (20000 // 32) * 31)  # every window of the eval set
            lines = [json.loads(l) for l in (root / "n-s0-C/snapshot_evals.jsonl").read_text().splitlines()]
            self.assertEqual([l["merge_last_k"] for l in lines], [1, 2, 3, 4])
            self.assertEqual([l["tokens"] for l in lines], [384, 512, 640, 768])
            self.assertAlmostEqual(lines[0]["val_mix"], lines[0]["merge_val_mix"], places=5)
            self.assertFalse(lines[0]["full"])

    def test_refuses_too_few_snapshots(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pretrain.train(tiny(snapshot_tokens=[384]), root / "c", device="cpu", log_every=0)
            with self.assertRaises(SystemExit):
                merge.merge(root / "c", root / "d", k=20, evaluate=False)


if __name__ == "__main__":
    unittest.main()
