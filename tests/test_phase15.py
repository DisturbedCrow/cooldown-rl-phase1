"""CPU tests of the Phase 1.5 code paths (W0). Every number here tests the code; none is an experimental result."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from rl import grpo, problems as P
from tests.test_rl import StubCharTokenizer, StubGenerator, read_jsonl, small_cfg, tiny_init

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = ROOT / "tests/golden"
# Wall-clock and memory fields differ run to run; every other field must be equal to the Phase 1 code's output.
TIMING = {"gen_s", "train_s", "sync_s", "step_s", "eval_s", "mem_alloc_gb", "mem_used_gb"}


def strip(rows):
    return [{k: v for k, v in r.items() if k not in TIMING} for r in rows]


class Phase1RegressionTest(unittest.TestCase):
    """Phase 1.5 changes no behaviour of rl.grpo for an existing config (prompt: 'Don't touch Phase 1')."""

    def test_the_phase1_cpu_case_reproduces_the_golden_logs(self):
        from tests.golden.make_grpo_golden import run_case
        with tempfile.TemporaryDirectory() as tmp:
            run = run_case(tmp)
            for name in ("steps.jsonl", "eval.jsonl"):
                want = strip(read_jsonl(GOLDEN / f"grpo_stub_{name}"))
                got = strip(read_jsonl(run / name))
                self.assertEqual(len(got), len(want), name)
                for a, b in zip(got, want):
                    self.assertEqual(a, b, f"{name} step {b.get('step')}")


class MeasureLossTest(unittest.TestCase):
    """W0.5: --measures loss (losses only) and the val_fwe loss set."""

    def test_loss_only_run_on_val_mix_val_fwe_and_tasks(self):
        from analysis.measure import run
        from tests.test_pretrain import tiny
        from train import pretrain
        self.assertEqual(run.MEASURES, ("trace", "eig", "density", "entropy", "interp", "spectra"),
                         "the default measure list (Phase 1) is unchanged")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pretrain.train(tiny(seq=64, total_tokens=2 * 2 * 2 * 64), root / "A", device="cpu")
            for sub, seed in (("val_mix", 1), ("val_fwe", 2)):
                d = root / "data/N" / sub
                d.mkdir(parents=True)
                np.random.default_rng(seed).integers(0, 256, 4000).astype(np.uint16).tofile(d / "x_000.bin")
            out = root / "loss.json"
            r = run.main(["--models", f"A={root / 'A'}", "--out", str(out), "--measures", "loss",
                          "--loss_sets", "val_mix", "val_fwe", "tasks", "--eval_dir", str(root / "data/N/val_mix"),
                          "--fwe_dir", str(root / "**/val_fwe"), "--tokenizer", "bytes", "--batches", "2",
                          "--batch_size", "2", "--micro_batch", "2", "--task_examples", "4", "--task_batch", "4",
                          "--task_kinds", "max", "min", "--task_sizes", '{"max": [2, 3], "min": [2, 3]}',
                          "--device", "cpu"])
            losses = r["models"]["A"]["losses"]
            self.assertEqual(sorted(losses), ["tasks", "val_fwe", "val_mix"])
            self.assertTrue(all(0 < v < 10 for v in losses.values()))
            sets = r["loss_sets"]
            self.assertEqual(sets["val_fwe"]["n_targets"], 2 * 2 * 63)
            self.assertNotEqual(sets["val_fwe"]["tokens_sha256"], sets["val_mix"]["tokens_sha256"])
            for section in ("hessian_trace", "top_eigenvalue", "density", "interpolation"):
                self.assertNotIn(section, r)
            self.assertTrue(json.loads(out.read_text())["meta"]["finished"])
            with self.assertRaises(SystemExit):  # val_fwe without its folder
                run.main(["--models", f"A={root / 'A'}", "--out", str(out), "--measures", "loss",
                          "--loss_sets", "val_fwe", "--tokenizer", "bytes", "--device", "cpu"])


if __name__ == "__main__":
    unittest.main()
