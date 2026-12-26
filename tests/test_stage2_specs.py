import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
SPECS = [ROOT / "configs/stage2/lr_sweep_a.json", ROOT / "configs/stage2/lr_sweep_b.json"]


class SweepSpecTest(unittest.TestCase):
    def jobs(self):
        return [j for p in SPECS for j in json.loads(p.read_text())["jobs"]]

    def test_every_job_has_8m_warmup_and_fixed_batch(self):
        for job in self.jobs():
            cfg = job["config"]
            self.assertEqual(cfg["warmup_tokens"], 8_000_000, job["name"])
            self.assertEqual(cfg["micro_batch"] * cfg["accum"] * cfg.get("seq", 1024), 131_072, job["name"])
            self.assertEqual(cfg["total_tokens"], 100_000_000, job["name"])

    def test_jobs_differ_only_in_lr_and_seed(self):
        configs = [{k: v for k, v in j["config"].items() if k not in ("peak_lr", "seed")} for j in self.jobs()]
        for cfg in configs[1:]:
            self.assertEqual(cfg, configs[0])
        pairs = sorted((j["config"]["peak_lr"], j["config"]["seed"]) for j in self.jobs())
        self.assertEqual(pairs, [(1e-3, 0), (1e-3, 1), (2e-3, 0), (4e-3, 0)])

    def test_job_names_are_unique(self):
        names = [j["name"] for j in self.jobs()]
        self.assertEqual(len(names), len(set(names)))


if __name__ == "__main__":
    unittest.main()
