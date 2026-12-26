"""train/runpod_chain.py: pushes never stall or kill training on their own, but three failures in a row stop the
chain (launch-1 prompt §2.5); stable runs stop early only on a certain clause failure."""
import json
import os
from pathlib import Path
import stat
import tempfile
import time
import types
import unittest

from train import hub_store, runpod_chain


class FlakyStore(hub_store.LocalStore):
    def __init__(self, root, failures):
        super().__init__(root)
        self.failures = failures

    def upload_many(self, pairs, message=""):
        if self.failures > 0:
            self.failures -= 1
            raise ConnectionError("simulated Hub outage")
        super().upload_many(pairs, message)


def ctx_for(root, store, pusher):
    args = types.SimpleNamespace(runs=str(root / "runs"), data_dir=str(root / "data/N"), max_minutes=3,
                                 ckpt_minutes=15, max_steps=None, rehearsal=False, poll_seconds=0.2)
    return runpod_chain.Ctx(args, store, pusher, None)


def long_job(name="n-sweep-lr1e-3-s0"):
    return {"name": name, "config": dict(shape="tiny", vocab_size=256, seq=32, micro_batch=2, accum=2, peak_lr=1e-3,
                                         warmup_tokens=128, total_tokens=10 ** 9, seed=0)}


class PusherTest(unittest.TestCase):
    def test_transient_failures_are_retried_and_reset(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = root / "runs/x"
            run.mkdir(parents=True)
            (run / "train_log.csv").write_text("step\n1\n")
            pusher = runpod_chain.Pusher(FlakyStore(root / "hub", failures=2), every=3600, retry=0.0)
            pusher.folders = [(run, "x")]
            self.assertTrue(pusher.push_now(attempts=3))
            self.assertEqual((pusher.failures, pusher.fatal, pusher.pushes), (0, False, 1))
            self.assertTrue((root / "hub/runs/x/train_log.csv").exists())

    def test_three_consecutive_failures_are_fatal(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "runs/x").mkdir(parents=True)
            (root / "runs/x/a.txt").write_text("1")
            pusher = runpod_chain.Pusher(FlakyStore(root / "hub", failures=99), every=3600, retry=0.0)
            pusher.folders = [(root / "runs/x", "x")]
            self.assertFalse(pusher.push_now(attempts=5))
            self.assertEqual((pusher.failures, pusher.fatal), (3, True))

    def test_store_made_read_only_mid_run_stops_the_job_cleanly(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            from tests.test_pretrain import write_data
            write_data(root / "data")
            (root / "hub").mkdir()
            store = hub_store.open_store(f"file://{root / 'hub'}")
            pusher = runpod_chain.Pusher(store, every=0.5, retry=0.3)
            pusher.start()
            ctx = ctx_for(root, store, pusher)
            job = long_job()
            log = root / "runs" / job["name"] / "train_log.csv"
            import threading

            def break_store_after_first_push():
                deadline = time.time() + 120
                while time.time() < deadline and not (root / "hub/runs" / job["name"] / "train_log.csv").exists():
                    time.sleep(0.1)
                for f in (root / "hub/runs" / job["name"]).rglob("*"):  # the remote goes read-only
                    os.chmod(f, stat.S_IRUSR | (stat.S_IXUSR if f.is_dir() else 0))
                os.chmod(root / "hub/runs" / job["name"], stat.S_IRUSR | stat.S_IXUSR)

            threading.Thread(target=break_store_after_first_push, daemon=True).start()
            try:
                code, segment, failure = runpod_chain.run_job(job, ctx)
            finally:
                pusher.stop()
                os.chmod(root / "hub/runs" / job["name"], stat.S_IRWXU)
                for f in (root / "hub/runs" / job["name"]).rglob("*"):
                    os.chmod(f, stat.S_IRWXU)
            self.assertEqual(failure, "push_failed")
            self.assertTrue(pusher.fatal)
            self.assertEqual(code, 0, "the trainer stopped cleanly on SIGTERM")
            self.assertEqual(segment["stopped_by_signal"], 15)
            self.assertFalse(segment["finished"])
            self.assertGreater(len(log.read_text().splitlines()), 1, "training ran while pushes were failing")


class CertainFailureTest(unittest.TestCase):
    def write(self, path, losses, nonfinite_last=0, step_tokens=1000):
        rows = ["step,tokens,lr,loss,grad_norm,tok_per_s,mem_gb,nonfinite,time"]
        rows += [f"{i + 1},{(i + 1) * step_tokens},0.001,{l},1,1,1,{nonfinite_last if i == len(losses) - 1 else 0},0"
                 for i, l in enumerate(losses)]
        path.write_text("\n".join(rows) + "\n")

    def test_spike_after_warmup_and_nonfinite_budget(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "log.csv"
            self.write(p, [10.0, 20.0, 8.0, 7.0, 6.0])
            self.assertIsNone(runpod_chain.certain_failure(p, warmup_tokens=2000, total_tokens=100_000),
                              "a spike inside warmup does not count")
            self.write(p, [10.0, 8.0, 7.0, 6.0, 9.5])
            self.assertIn("clause 2", runpod_chain.certain_failure(p, 2000, 100_000))
            self.write(p, [10.0, 8.0, 7.0, 6.0, 5.9], nonfinite_last=1)
            self.assertIsNone(runpod_chain.certain_failure(p, 2000, 100_000), "1 of 100 planned steps is allowed")
            self.write(p, [10.0, 8.0, 7.0, 6.0, 5.9], nonfinite_last=2)
            self.assertIn("clause 1", runpod_chain.certain_failure(p, 2000, 100_000))


if __name__ == "__main__":
    unittest.main()
