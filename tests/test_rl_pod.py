"""train/rl_pod.py: the probe runs a 10-step rl.grpo and reports seconds per step after warm-up."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from train import rl_pod
from tools import colab_prerl


class RLPodTest(unittest.TestCase):
    def test_probe_reports_seconds_per_step(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "w.pt").write_bytes(b"x")

            def fake_run(cmd, cwd=None, env=None, **kw):
                if cmd[0] == "nvidia-smi":
                    return mock.Mock(stdout="NVIDIA GeForce RTX 4090\n", returncode=0)
                self.assertIn("steps=10", cmd)
                self.assertIn("eval_every=0", cmd)
                out = Path(cmd[cmd.index("--out") + 1])
                out.mkdir(parents=True)
                (out / "steps.jsonl").write_text("".join(json.dumps({"step": s, "step_s": 30.0 if s <= 2 else 6.0,
                                                                     "gen_s": 3.0, "train_s": 3.0}) + "\n"
                                                         for s in range(1, 11)))
                return mock.Mock(returncode=0)

            with mock.patch.object(colab_prerl, "weights", return_value=root / "w.pt"), \
                    mock.patch("subprocess.run", side_effect=fake_run):
                code = rl_pod.main(["--probe", "--work", str(root / "work")])
            self.assertEqual(code, 0)
            r = json.loads((root / "work/rl-pod-rl/probe.json").read_text())
            self.assertEqual(r["seconds_per_step_after_step2"], 6.0)
            self.assertEqual(r["steps"], 10)
            self.assertIn("4090", r["gpu"])


if __name__ == "__main__":
    unittest.main()
