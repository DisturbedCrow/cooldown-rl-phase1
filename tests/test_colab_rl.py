"""tools/colab_rl.py runs pair_job's exact command per job, skips done jobs, and its results round-trip the collector."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

from tools import colab_collect, colab_prerl, colab_rl


class ColabRLTest(unittest.TestCase):
    def test_runs_the_pair_job_command_and_round_trips(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "n-s1-C.pt").write_bytes(b"weights")
            calls = []

            def fake_run(cmd, cwd, stdout, stderr, env):
                calls.append(cmd)
                out = Path(cmd[cmd.index("--out") + 1])
                out.mkdir(parents=True, exist_ok=True)
                (out / "segment.json").write_text('{"step": 300, "finished": true}')
                (out / "eval.jsonl").write_text('{"step": 0, "pass1": 0.2}\n{"step": 300, "pass1": 0.5}\n')
                stdout.write("ok\n")
                return mock.Mock(returncode=0)

            jobs = [{"name": "rl-n-s1-C-lr1e-5", "init": "n-s1-C.pt", "lr": 1e-05},
                    {"name": "rl-n-s2-D-lr1e-5", "init": "n-s2-D.pt", "lr": 1e-05}]
            printed = []
            with mock.patch.object(colab_prerl, "weights", side_effect=lambda s, f: root / f), \
                    mock.patch.object(colab_rl, "done_elsewhere", side_effect=lambda n: "wave2" if "D" in n else None), \
                    mock.patch("subprocess.run", side_effect=fake_run), \
                    mock.patch("builtins.print", side_effect=lambda *a, **k: printed.append(" ".join(map(str, a)))):
                colab_rl.main(["--jobs", json.dumps(jobs), "--work", str(root / "work")])
            self.assertEqual(len(calls), 1, "the job done elsewhere is skipped")
            cmd = calls[0]
            self.assertEqual(cmd[1:3], ["-m", "rl.grpo"])
            self.assertEqual(cmd[cmd.index("--lr") + 1], "1e-05")
            self.assertEqual(cmd[cmd.index("--backend") + 1], "vllm")
            self.assertTrue(cmd[cmd.index("--task-config") + 1].endswith("configs/stage4/task_config_track_n.json"))
            self.assertTrue(any(l.startswith("@@SKIP rl-n-s2-D-lr1e-5") for l in printed))
            text = "\n".join(printed)
            written, _ = colab_collect.collect(text, results=root / "results", account="test")
            self.assertEqual(written, ["rl-rl-n-s1-C-lr1e-5"])
            folder = root / "results/stage4/colab/rl-n-s1-C-lr1e-5"
            self.assertEqual(json.loads((folder / "segment.json").read_text())["step"], 300)
            self.assertEqual(len((folder / "eval.jsonl").read_text().splitlines()), 2)
            self.assertEqual(json.loads((folder / "run.json").read_text())["returncode"], 0)

    def test_skips_a_run_already_finished_in_its_own_work_folder(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp) / "work"
            (Path(tmp) / "n-s1-B.pt").write_bytes(b"weights")
            done = work / "rl" / "rl-n-s1-C-lr1e-5"
            done.mkdir(parents=True)
            (done / "segment.json").write_text('{"step": 300, "finished": true}')
            half = work / "rl" / "rl-n-s1-B-lr1e-5"
            half.mkdir(parents=True)
            (half / "segment.json").write_text('{"step": 120, "finished": false}')
            calls, printed = [], []
            jobs = [{"name": "rl-n-s1-C-lr1e-5", "init": "n-s1-C.pt", "lr": 1e-05},
                    {"name": "rl-n-s1-B-lr1e-5", "init": "n-s1-B.pt", "lr": 1e-05}]
            with mock.patch.object(colab_prerl, "weights", side_effect=lambda s, f: Path(tmp) / f), \
                    mock.patch.object(colab_rl, "done_elsewhere", return_value=None), \
                    mock.patch("subprocess.run", side_effect=lambda cmd, **k: calls.append(cmd) or mock.Mock(returncode=0)), \
                    mock.patch("builtins.print", side_effect=lambda *a, **k: printed.append(" ".join(map(str, a)))):
                colab_rl.main(["--jobs", json.dumps(jobs), "--work", str(work)])
            self.assertEqual(len(calls), 1, "only the unfinished run starts (it resumes from its own checkpoint)")
            self.assertIn("rl-n-s1-B-lr1e-5", calls[0][calls[0].index("--out") + 1])
            self.assertTrue(any(l.startswith("@@SKIP rl-n-s1-C-lr1e-5 done here") for l in printed))


if __name__ == "__main__":
    unittest.main()
