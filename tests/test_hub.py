import json
from pathlib import Path
import tempfile
import unittest

from train import hub_store, run_pair


def make_run(folder, payload=b"weights"):
    folder.mkdir(parents=True)
    (folder / "ckpt.pt").write_bytes(payload)
    (folder / "ckpt.json").write_text(json.dumps({"step": 3}))
    (folder / "eval.jsonl").write_text("{}\n")
    (folder / "snapshots").mkdir()
    (folder / "snapshots/tokens_000000000640.pt").write_bytes(b"snap")
    (folder / "stdout.log").write_text("travels too (prompt §8)")
    (folder / "ckpt.pt.tmp").write_bytes(b"being written: never uploaded")
    return folder


class HubTest(unittest.TestCase):
    def test_push_is_idempotent_and_pull_restores(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = make_run(root / "n-s0-stable")
            store = hub_store.open_store(f"file://{root / 'hub'}")
            up, skip = hub_store.push(run, store)
            self.assertEqual(sorted(up), ["runs/n-s0-stable/ckpt.json", "runs/n-s0-stable/ckpt.pt",
                                          "runs/n-s0-stable/eval.jsonl",
                                          "runs/n-s0-stable/snapshots/tokens_000000000640.pt",
                                          "runs/n-s0-stable/stdout.log"])
            self.assertEqual(skip, [])
            up2, skip2 = hub_store.push(run, store)
            self.assertEqual((up2, len(skip2)), ([], 5), "unchanged files must not be uploaded again")
            (run / "ckpt.pt").write_bytes(b"newer weights")
            up3, _ = hub_store.push(run, store)
            self.assertEqual(up3, ["runs/n-s0-stable/ckpt.pt"])
            got = hub_store.pull(store, "n-s0-stable", root / "restored")
            self.assertEqual(len(got), 5)
            self.assertTrue(hub_store.verified(run, store, "ckpt.pt"))
            (run / "ckpt.pt").write_bytes(b"changed after the push")
            self.assertFalse(hub_store.verified(run, store, "ckpt.pt"))
            self.assertEqual((root / "restored/ckpt.pt").read_bytes(), b"newer weights")
            self.assertTrue((root / "restored/snapshots/tokens_000000000640.pt").exists())
            self.assertEqual(hub_store.pull(store, "missing-run", root / "none"), [])

    def test_run_pair_pulls_missing_parent_from_hub(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            from tests.test_pretrain import write_data
            inputs = root / "input"
            write_data(inputs / "data-kernel/data")
            store = hub_store.open_store(f"file://{root / 'hub'}")
            hub_store.push(make_run(root / "local" / "n-s0-stable"), store)
            job = {"name": "n-s0-B", "track": "N", "init_from": "n-s0-stable", "config": {"seed": 0}}
            with self.assertRaises(SystemExit):
                run_pair.resolve(job, inputs)  # not attached and no hub: refused, as before
            cfg, resume, init = run_pair.resolve(job, inputs, None, f"file://{root / 'hub'}", root / "cache")
            self.assertEqual(resume, [])
            self.assertEqual(init, [str(root / "cache/n-s0-stable")])
            self.assertTrue((root / "cache/n-s0-stable/ckpt.pt").exists())
            # A job whose own earlier segment is on the hub resumes from it.
            hub_store.push(make_run(root / "local" / "n-s0-B"), store)
            _, resume2, _ = run_pair.resolve(job, inputs, None, f"file://{root / 'hub'}", root / "cache")
            self.assertEqual(resume2, [str(root / "cache/n-s0-B")])


if __name__ == "__main__":
    unittest.main()


class HubStoreLazy404Test(unittest.TestCase):
    def test_missing_folder_404_raised_while_iterating_means_empty(self):
        # Found against the real Hub on 2026-12-27: list_repo_tree is lazy, so the "folder does not exist yet"
        # error comes during iteration; before the fix every new job's first push failed.
        from huggingface_hub.errors import EntryNotFoundError

        class LazyApi:
            def list_repo_tree(self, *a, **k):
                def gen():
                    raise EntryNotFoundError("runs/x does not exist on main")
                    yield
                return gen()

        store = hub_store.HubStore.__new__(hub_store.HubStore)
        store.api, store.repo = LazyApi(), "o/r"
        self.assertEqual(store.remote_hashes("runs/x"), {})
