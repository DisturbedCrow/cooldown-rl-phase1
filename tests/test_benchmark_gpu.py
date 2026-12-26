import json
from pathlib import Path
import sys
import tempfile
import unittest

from train import benchmark_gpu


def run(argv):
    old = sys.argv
    sys.argv = ["benchmark_gpu", *argv]
    try:
        benchmark_gpu.main()
    finally:
        sys.argv = old


class BenchmarkTest(unittest.TestCase):
    def test_tiny_run_reports_throughput_at_fixed_batch(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = ["--shapes", "tiny", "--micro_batches", "8", "--variants", "baseline",
                    "--steps", "2", "--timed_from", "1", "--out", tmp]
            run(args)
            run(args)  # a second run into the same folder must not resume or append
            result = json.loads((Path(tmp) / "benchmark.json").read_text())
            self.assertEqual(len(result["runs"]), 1)
            row = result["runs"]["tiny/mb8/baseline"]
            self.assertEqual(row["accum"], 16, "131,072 / (8 x 1024)")
            self.assertGreater(row["tok_per_s"], 0)
            self.assertEqual(row["steps"], 2, "stale log or checkpoint from the earlier run was reused")
            self.assertFalse((Path(tmp) / "tiny-mb8-baseline/ckpt.pt").exists(), "checkpoint left on disk")

    def test_indivisible_micro_batch_is_skipped(self):
        self.assertIn("skipped", benchmark_gpu.run_one("tiny", 3, "baseline", 2, 1, Path("/nonexistent")))


if __name__ == "__main__":
    unittest.main()
