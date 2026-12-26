"""rl/pair_job.py finds inputs under the Kaggle input root, gives each run its own GPU and resumes earlier segments."""
import importlib
import json
import os
from pathlib import Path
import tempfile
import unittest


class PairJobTest(unittest.TestCase):
    def test_commands_find_inputs_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "input/cooldown-phase1-n-s0-weights").mkdir(parents=True)
            (root / "input/cooldown-phase1-n-s0-weights/n-s0-B.pt").write_bytes(b"x")
            (root / "input/prev-kernel/rl-n-s0-B-lr1e-5").mkdir(parents=True)
            (root / "input/prev-kernel/rl-n-s0-B-lr1e-5/config.json").write_text("{}")
            (root / "task_config.json").write_text(json.dumps({"tasks": [{"kind": "add", "size": 3}]}))
            os.environ["JOB_KAGGLE_ROOT"] = str(root)
            import rl.pair_job as pj
            pj = importlib.reload(pj)
            try:
                cmd = pj.command({"name": "rl-n-s0-B-lr1e-5", "init": "n-s0-B.pt", "lr": 1e-5},
                                 root / "task_config.json", "hf", root / "out", 650)
                self.assertIn(str(root / "input/cooldown-phase1-n-s0-weights/n-s0-B.pt"), cmd)
                self.assertEqual(cmd[cmd.index("--resume_from") + 1], str(root / "input/prev-kernel/rl-n-s0-B-lr1e-5"))
                fresh = pj.command({"name": "rl-n-s0-A-lr1e-5", "init": "n-s0-B.pt", "lr": 1e-5},
                                   root / "task_config.json", "hf", root / "out", 650)
                self.assertNotIn("--resume_from", fresh)
                hub = pj.command({"name": "x", "init": "HuggingFaceTB/SmolLM2-135M", "lr": 1e-5,
                                  "args": ["--revision", "abc"]}, root / "task_config.json", "vllm", root / "out", 650)
                self.assertEqual(hub[hub.index("--init") + 1], "HuggingFaceTB/SmolLM2-135M")
                self.assertEqual(hub[-2:], ["--revision", "abc"])
                self.assertEqual(pj.main(["--jobs", json.dumps([{"name": "a", "init": "n-s0-B.pt", "lr": 1e-5}]),
                                          "--task_config", str(root / "task_config.json"), "--dry_run"]), 0)
                with self.assertRaises(SystemExit):
                    pj.main(["--jobs", json.dumps([{"name": str(i), "init": "n-s0-B.pt", "lr": 1e-5} for i in range(3)]),
                             "--task_config", str(root / "task_config.json"), "--dry_run"])
            finally:
                os.environ.pop("JOB_KAGGLE_ROOT")
                importlib.reload(pj)


if __name__ == "__main__":
    unittest.main()
