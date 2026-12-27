"""train/export_kaggle.py: fp16 single-file models that train.load reads, uploaded as a public Kaggle dataset."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

import torch

from train import export_kaggle, merge, pretrain
from train.load import load_model
from tests.test_pretrain import tiny, write_data

FAKE = r'''
import json, sys
from pathlib import Path
log = Path(sys.argv[0]).with_name("calls.jsonl")
with log.open("a") as f:
    f.write(json.dumps(sys.argv[1:]) + "\n")
if sys.argv[1:3] == ["datasets", "files"]:
    exists = Path(sys.argv[0]).with_name("exists")
    if not exists.exists():
        print("404 - Not Found"); sys.exit(1)
if sys.argv[1:3] == ["datasets", "create"]:
    Path(sys.argv[0]).with_name("exists").write_text("1")
'''


class ExportTest(unittest.TestCase):
    def test_export_reads_back_and_creates_then_versions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = write_data(root / "data")
            evals = {"val_mix": str(data / "val_mix")}
            runs = root / "runs"
            pretrain.train(tiny(total_tokens=4 * 128, data_dir=str(data / "train"), eval_dirs=evals, eval_batches=1),
                           runs / "n-s0-stable", device="cpu", log_every=0)
            pretrain.train(tiny(total_tokens=6 * 128, data_dir=str(data / "train"), eval_dirs=evals, eval_batches=1,
                                snapshot_tokens=[640, 768]), runs / "n-s0-C", init_from=[runs / "n-s0-stable"],
                           device="cpu", log_every=0)
            pretrain.train(tiny(total_tokens=6 * 128, data_dir=str(data / "train"), eval_dirs=evals, eval_batches=1,
                                decay_start_tokens=512), runs / "n-s0-B", init_from=[runs / "n-s0-stable"],
                           device="cpu", log_every=0, max_steps_this_segment=1)  # unfinished: not exported
            merge.merge(runs / "n-s0-C", runs / "n-s0-D", k=2, evaluate=False)
            files = export_kaggle.build(0, runs, root / "out")
            self.assertEqual([f["file"] for f in files], ["n-s0-stable.pt", "n-s0-C.pt", "n-s0-D.pt"])
            ids = torch.randint(0, 256, (1, 16))
            for name, ref in (("n-s0-stable", runs / "n-s0-stable"), ("n-s0-D", runs / "n-s0-D")):
                exported, cfg = load_model(root / "out" / f"{name}.pt")
                original, _ = load_model(ref)
                self.assertEqual(cfg["shape"], "tiny")
                with torch.no_grad():
                    self.assertTrue(torch.allclose(exported(input_ids=ids).logits, original(input_ids=ids).logits,
                                                   atol=5e-2), name)
            fake = root / "fake_kaggle.py"
            fake.write_text(FAKE)
            self.assertEqual(export_kaggle.upload(root / "out", "owner", 0, [sys.executable, str(fake)]), ("create", 0))
            self.assertEqual(export_kaggle.upload(root / "out", "owner", 0, [sys.executable, str(fake)]), ("version", 0))
            meta = json.loads((root / "out/dataset-metadata.json").read_text())
            self.assertEqual(meta["id"], "owner/cooldown-phase1-n-s0-weights")
            calls = [json.loads(l) for l in (root / "calls.jsonl").read_text().splitlines()]
            self.assertIn("--public", sum(calls, []), "the dataset is created public (human request 2026-12-27)")


if __name__ == "__main__":
    unittest.main()
