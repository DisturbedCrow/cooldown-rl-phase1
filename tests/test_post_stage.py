"""Post stage of train/runpod_chain.py: time-capped measurements on a seed's A, B, C, D pulled from the store."""
import json
from pathlib import Path
import sys
import tempfile
import time
import types
import unittest

from train import hub_store, merge, pretrain, runpod_chain
from tests.test_pretrain import tiny, write_data


class PostStageTest(unittest.TestCase):
    def test_time_cap_stops_a_command(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = time.monotonic()
            code, timed_out = runpod_chain.run_capped([sys.executable, "-c", "import time; time.sleep(60)"], 0.02,
                                                      Path(tmp) / "log")
            self.assertTrue(timed_out)
            self.assertIsNone(code)
            self.assertLess(time.monotonic() - t, 30)

    def test_measure_pulls_arms_from_the_store_and_pushes_the_result(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = write_data(root / "data")
            evals = {"val_mix": str(data / "val_mix"), "val_fwe": str(data / "val_fwe")}
            store = hub_store.open_store(f"file://{root / 'hub'}")
            made = root / "made"
            stable = tiny(total_tokens=4 * 128, data_dir=str(data / "train"), eval_dirs=evals, eval_batches=1)
            pretrain.train(stable, made / "n-s1-stable", device="cpu", log_every=0)
            pretrain.train(tiny(total_tokens=6 * 128, data_dir=str(data / "train"), eval_dirs=evals, eval_batches=1,
                                decay_start_tokens=512), made / "n-s1-B", init_from=[made / "n-s1-stable"],
                           device="cpu", log_every=0)
            pretrain.train(tiny(total_tokens=6 * 128, data_dir=str(data / "train"), eval_dirs=evals, eval_batches=1,
                                snapshot_tokens=[640, 768]), made / "n-s1-C", init_from=[made / "n-s1-stable"],
                           device="cpu", log_every=0)
            merge.merge(made / "n-s1-C", made / "n-s1-D", k=2, evaluate=False)
            for run in ("n-s1-stable", "n-s1-B", "n-s1-C", "n-s1-D"):
                hub_store.push(made / run, store)
            pusher = runpod_chain.Pusher(store, every=3600, retry=0.0)
            args = types.SimpleNamespace(runs=str(root / "pod/runs"), data_dir=str(data), max_minutes=5,
                                         ckpt_minutes=15, max_steps=None, rehearsal=False, poll_seconds=0.2)
            ctx = runpod_chain.Ctx(args, store, pusher, None)
            runpod_chain.post_measure(ctx, [1], minutes=5,
                                      extra=["--smoke", "--tokenizer", "bytes", "--measures", "trace", "spectra",
                                             "--loss_sets", "val_mix"])
            out = json.loads((root / "pod/runs/measure-n-s1/measure.json").read_text())
            self.assertEqual(sorted(out["models"]), ["A", "B", "C", "D"])
            self.assertIn("hessian_trace", out)
            self.assertIn("runs/measure-n-s1/measure.json", store.list("runs/measure-n-s1"))
            # A seed whose arms are not in the store is skipped, not an error.
            runpod_chain.post_measure(ctx, [2], minutes=1, extra=["--smoke"])
            self.assertFalse((root / "pod/runs/measure-n-s2/measure.json").exists())


if __name__ == "__main__":
    unittest.main()


class PostCalibrateTest(unittest.TestCase):
    def test_sweeps_a_then_b_c_d_with_identical_settings_until_the_cap(self):
        with tempfile.TemporaryDirectory() as tmp:
            calls = []
            orig_paths, orig_run = runpod_chain.arm_paths, runpod_chain.run_capped
            runpod_chain.arm_paths = lambda ctx, seed, **kw: {a: Path(tmp) / a for a in "ABCD"}
            runpod_chain.run_capped = lambda cmd, minutes, log: (calls.append(cmd), (3 if "/A" in cmd[-5] else 0, False))[1]
            try:
                args = types.SimpleNamespace(runs=tmp, data_dir=tmp, max_minutes=5, ckpt_minutes=15, max_steps=None,
                                             rehearsal=False, poll_seconds=0.2)
                ctx = runpod_chain.Ctx(args, None, None, None)
                runpod_chain.post_calibrate(ctx, 0, minutes=10)
            finally:
                runpod_chain.arm_paths, runpod_chain.run_capped = orig_paths, orig_run
            self.assertEqual([c[c.index("--model") + 1].split("/")[-1] for c in calls], ["A", "B", "C", "D"])
            self.assertTrue(all(c[-4:] == ["--problems", "16", "--n", "32"] for c in calls), calls[0])


class PostCalibrateTrackSTest(unittest.TestCase):
    def test_track_s_calibration_uses_its_marker(self):
        with tempfile.TemporaryDirectory() as tmp:
            calls = []
            orig_paths, orig_run = runpod_chain.arm_paths, runpod_chain.run_capped
            runpod_chain.arm_paths = lambda ctx, seed, **kw: {a: Path(tmp) / a for a in "ABCD"}
            runpod_chain.run_capped = lambda cmd, minutes, log: (calls.append(cmd), (0, False))[1]
            try:
                args = types.SimpleNamespace(runs=tmp, data_dir=tmp, max_minutes=5, ckpt_minutes=15, max_steps=None,
                                             rehearsal=False, poll_seconds=0.2)
                runpod_chain.post_calibrate(runpod_chain.Ctx(args, None, None, None), "s", minutes=10)
                runpod_chain.post_calibrate(runpod_chain.Ctx(args, None, None, None), 0, minutes=10)
            finally:
                runpod_chain.arm_paths, runpod_chain.run_capped = orig_paths, orig_run
            self.assertTrue(all(c[-2:] == ["--marker", "Final answer:"] for c in calls[:4]), calls[0])
            self.assertTrue(all("--marker" not in c for c in calls[4:]), "Track N calibration keeps ####")
