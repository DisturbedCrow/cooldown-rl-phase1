"""Pod start checks run in the prescribed order and stop at the first failure (launch-1 prompt §2.4).

Fixtures (temp dirs only): a fake nvidia-smi and a fake `kaggle` CLI that serves a tiny data tree, a file:// store.
"""
import hashlib
import json
import os
from pathlib import Path
import stat
import sys
import tempfile
import unittest

import numpy as np

from train import hub_store, pod_checks

FAKE_KAGGLE = r'''
import re, shutil, sys
from pathlib import Path
args = sys.argv[1:]
Path(sys.argv[0]).with_name("kaggle_called").write_text(" ".join(args))
src = Path(sys.argv[0]).with_name("served")
dest = Path(args[args.index("-p") + 1])
pattern = args[args.index("--file-pattern") + 1] if "--file-pattern" in args else None
for f in src.rglob("*"):
    rel = f.relative_to(src)
    if f.is_file() and (pattern is None or re.search(pattern, str(rel))):
        (dest / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(f, dest / rel)
'''


def serve_tiny_data(root):
    """A kernel-output-shaped tree served/data/N/{train,val_mix,val_fwe}/*.bin plus a correct manifest."""
    served = root / "served"
    files, rng = [], np.random.default_rng(0)
    sizes = {"train": 4000, "val_mix": 1000, "val_fwe": 500}
    for split, n in sizes.items():
        path = served / "data/N" / split / f"{split}_000.bin"
        path.parent.mkdir(parents=True)
        rng.integers(0, 256, n, dtype=np.uint16).tofile(path)
        files.append({"file": f"N/{split}/{path.name}", "tokens": n,
                      "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    manifest = {"track": "N", "files": files}
    (served / "data/N/manifest.json").write_text(json.dumps(manifest))
    (root / "manifest.json").write_text(json.dumps(manifest))
    script = root / "fake_kaggle.py"
    script.write_text(FAKE_KAGGLE)
    return sizes, [sys.executable, str(script)]


def gpu(names):
    return [sys.executable, "-c", "print(%r)" % "\n".join(names)]


class PodChecksTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.sizes, self.kaggle = serve_tiny_data(self.root)
        self.store = hub_store.open_store(f"file://{self.root / 'hub'}")
        (self.root / "hub").mkdir()
        from tests.test_pretrain import tiny
        self.warm = tiny(total_tokens=10 ** 6)

    def tearDown(self):
        os.chmod(self.root / "hub", stat.S_IRWXU)
        self.tmp.cleanup()

    def run_checks(self, **kw):
        args = dict(store=self.store, data_root=self.root / "data", runs=self.root / "runs",
                    gpu_cmd=gpu(["NVIDIA GeForce RTX 4090"]), min_disk_gb=0, kaggle_cmd=self.kaggle,
                    kernel="owner/data/1", manifest_path=self.root / "manifest.json", expected_tokens=self.sizes,
                    warmup_config=self.warm, min_tok_s=0)
        args.update(kw)
        ok = pod_checks.run_all(**args)
        return ok, json.loads((self.root / "runs/pod-checks.json").read_text())

    def test_all_seven_pass_in_order(self):
        ok, results = self.run_checks()
        self.assertTrue(ok, results)
        self.assertEqual([r["check"] for r in results],
                         ["gpu", "disk", "hf_write", "kaggle", "data", "eval", "warmup"])
        self.assertEqual(self.store.list("runs/_probe"), [], "the probe file is deleted again")
        self.assertTrue((self.root / "data/data/N/train/train_000.bin").exists())

    def test_two_gpus_stop_before_anything_else_runs(self):
        ok, results = self.run_checks(gpu_cmd=gpu(["NVIDIA GeForce RTX 4090", "NVIDIA GeForce RTX 4090"]))
        self.assertFalse(ok)
        self.assertEqual([r["check"] for r in results], ["gpu"])
        self.assertFalse((self.root / "kaggle_called").exists())

    def test_wrong_gpu_fails(self):
        ok, results = self.run_checks(gpu_cmd=gpu(["NVIDIA A100 80GB PCIe"]))
        self.assertEqual((ok, results[-1]["check"]), (False, "gpu"))

    def test_unwritable_repo_fails_at_check_3_before_kaggle(self):
        os.chmod(self.root / "hub", stat.S_IRUSR | stat.S_IXUSR)
        ok, results = self.run_checks()
        self.assertFalse(ok)
        self.assertEqual([r["check"] for r in results], ["gpu", "disk", "hf_write"])
        self.assertFalse((self.root / "kaggle_called").exists())

    def test_hash_mismatch_fails_at_check_5(self):
        bad = json.loads((self.root / "manifest.json").read_text())
        bad["files"][0]["sha256"] = "0" * 64
        (self.root / "served/data/N/manifest.json").write_text(json.dumps(bad))
        (self.root / "manifest.json").write_text(json.dumps(bad))
        ok, results = self.run_checks()
        self.assertEqual((ok, results[-1]["check"]), (False, "data"))
        self.assertIn("HASH MISMATCH", results[-1]["detail"])

    def test_kaggle_manifest_must_match_the_committed_one(self):
        other = json.loads((self.root / "manifest.json").read_text())
        other["files"][1]["sha256"] = "f" * 64
        (self.root / "served/data/N/manifest.json").write_text(json.dumps(other))
        ok, results = self.run_checks()
        self.assertEqual((ok, results[-1]["check"]), (False, "kaggle"))

    def test_slow_warmup_fails_last(self):
        ok, results = self.run_checks(min_tok_s=10 ** 12)
        self.assertEqual((ok, results[-1]["check"], len(results)), (False, "warmup", 7))


if __name__ == "__main__":
    unittest.main()
