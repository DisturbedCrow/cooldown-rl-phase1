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
                self.assertEqual(pj.lanes(list(range(5))), [[0, 2, 4], [1, 3]])
                self.assertEqual(pj.main(["--jobs", json.dumps([{"name": str(i), "init": "n-s0-B.pt", "lr": 1e-5}
                                                                for i in range(5)]),
                                          "--task_config", str(root / "task_config.json"), "--dry_run"]), 0)
                with self.assertRaises(SystemExit):  # duplicate names would share one output folder
                    pj.main(["--jobs", json.dumps([{"name": "a", "init": "n-s0-B.pt", "lr": 1e-5}] * 2),
                             "--task_config", str(root / "task_config.json"), "--dry_run"])
            finally:
                os.environ.pop("JOB_KAGGLE_ROOT")
                importlib.reload(pj)

    def test_finished_runs_are_skipped_and_pruned(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            prev = root / "input/prev-kernel/rl-done"
            prev.mkdir(parents=True)
            (prev / "config.json").write_text("{}")
            (prev / "segment.json").write_text(json.dumps({"step": 300, "finished": True}))
            half = root / "input/prev-kernel/rl-half"
            half.mkdir(parents=True)
            (half / "config.json").write_text("{}")
            (half / "segment.json").write_text(json.dumps({"step": 120, "finished": False}))
            os.environ["JOB_KAGGLE_ROOT"] = str(root)
            import rl.pair_job as pj
            pj = importlib.reload(pj)
            try:
                self.assertTrue(pj.finished_before("rl-done"))
                self.assertFalse(pj.finished_before("rl-half"))
                self.assertFalse(pj.finished_before("rl-new"))
                run = root / "out/rl-x"
                for step in ("step_000275", "step_000300"):
                    (run / "checkpoints" / step).mkdir(parents=True)
                    (run / "checkpoints" / step / "model.safetensors").write_bytes(b"w" * 10)
                    (run / "checkpoints" / step / "trainer_state.pt").write_bytes(b"o" * 20)
                (run / "init_hf").mkdir()
                (run / "init_hf/model.safetensors").write_bytes(b"i" * 5)
                (run / "steps.jsonl").write_text("{}\n")
                (run / "segment.json").write_text(json.dumps({"step": 120, "finished": False}))
                self.assertEqual(pj.prune_finished(run), 0)  # unfinished: the next session resumes from it
                self.assertTrue((run / "checkpoints/step_000275/trainer_state.pt").exists())
                (run / "segment.json").write_text(json.dumps({"step": 300, "finished": True}))
                self.assertEqual(pj.prune_finished(run), 10 + 20 + 20 + 5)
                self.assertEqual(sorted(p.name for p in (run / "checkpoints").iterdir()), ["step_000300"])
                self.assertEqual([p.name for p in (run / "checkpoints/step_000300").iterdir()], ["model.safetensors"])
                self.assertFalse((run / "init_hf").exists())
                self.assertTrue((run / "steps.jsonl").exists())
                results = {}
                args = type("A", (), {"min_start_minutes": 20, "save_margin_minutes": 6, "backend": "hf",
                                      "out": str(root / "out"), "dry_run": True})()
                import time
                pj.run_lane(0, [{"name": "rl-done", "init": "x", "lr": 1e-5}, {"name": "rl-late", "init": "x", "lr": 1e-5}],
                            args, root / "tc.json", time.monotonic() + 60 * 10, results)
                self.assertTrue(results["rl-done"]["status"].startswith("skipped"))
                self.assertTrue(results["rl-late"]["status"].startswith("not started"))
            finally:
                os.environ.pop("JOB_KAGGLE_ROOT")
                importlib.reload(pj)


if __name__ == "__main__":
    unittest.main()
