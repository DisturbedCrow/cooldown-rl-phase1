"""tools/azure_dispatch.py: the job registry and the per-GPU job dict (no network, no ssh)."""
import json
import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import azure_dispatch as d  # noqa: E402


class DispatchTest(unittest.TestCase):
    def test_registry_covers_the_63_jobs_x1_first_with_their_task_configs(self):
        jobs = d.stage4_jobs()
        self.assertEqual(len(jobs), 63)
        names = list(jobs)
        self.assertTrue(all(n.startswith("rl-x1-") for n in names[:9]), "X1 (the longest runs) go first")
        self.assertTrue(all(jobs[n]["task_config"] == d.X1 for n in names if n.startswith("rl-x1-")))
        self.assertTrue(all(jobs[n]["task_config"] == d.TRACK_N for n in names if not n.startswith("rl-x1-")))
        self.assertEqual(jobs["rl-kl-n-s0-A-lr3e-5"]["args"], ["--set", "kl_coef=0.001"])

    def test_a100_memory_share_merges_into_the_jobs_own_set(self):
        kl = {"name": "rl-kl-n-s0-A-lr3e-5", "init": "n-s0-stable.pt", "lr": 3e-5, "args": ["--set", "kl_coef=0.001"]}
        a = d.for_gpu(kl, "A100")["args"]
        self.assertEqual(a.count("--set"), 1, "a second --set would replace kl_coef (argparse keeps the last)")
        self.assertIn("kl_coef=0.001", a)
        self.assertIn(f"vllm_gpu_memory_utilization={d.A100_VLLM_MEM}", a)
        plain = d.for_gpu({"name": "x", "init": "i", "lr": 1e-5}, "A100")["args"]
        self.assertEqual(plain, ["--set", f"vllm_gpu_memory_utilization={d.A100_VLLM_MEM}"])
        self.assertEqual(d.for_gpu(kl, "T4"), kl, "a T4 runs the job unchanged")
        self.assertEqual(kl["args"], ["--set", "kl_coef=0.001"], "the registry's dict is not mutated")
        self.assertNotIn("gpu", d.for_gpu({"name": "x", "init": "i", "lr": 1e-5, "gpu": "A100"}, "A100"))


if __name__ == "__main__":
    unittest.main()
