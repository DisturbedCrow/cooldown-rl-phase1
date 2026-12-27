"""--plan tracks (Track S) end to end on CPU through train/runpod_chain.py, with --rehearsal sizes.

A fixture "converted checkpoint" (step 0, the real s-stable config at rehearsal sizes) stands in for the Kaggle
conversion output; the plan re-warms it into s-stable (arm A), branches s-B and s-C, and merges s-D. Fixture data only.
"""
import json
from pathlib import Path
import tempfile
import unittest

from train import hub_store, pretrain, runpod_chain
from tests.test_rehearsal import markov_tokens


class TracksPlanTest(unittest.TestCase):
    def test_rewarm_branches_and_merge(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for split, n, seed in (("train", 300_000, 1), ("val_mix", 20_000, 2)):
                (root / "data/S" / split).mkdir(parents=True)
                markov_tokens(n, seed).tofile(root / "data/S" / split / f"{split}_000.bin")
            runs = root / "runs"
            (stable,) = [j for j in runpod_chain.load_jobs("tracks", 0, None, rehearsal=True) if j["name"] == "s-stable"]
            cfg = pretrain.default_config(**stable["config"])
            cfg["data_dir"] = str(root / "data/S/train")
            pretrain.train(cfg, runs / "_converted/track_s/ckpt", max_steps_this_segment=0, device="cpu", log_every=0)
            hub = f"file://{root / 'hub'}"
            code = runpod_chain.main(["--plan", "tracks", "--rehearsal", "--hub_repo", hub, "--data_dir",
                                      str(root / "data/S"), "--runs", str(runs), "--pod_tag", "tracks",
                                      "--poll_seconds", "0.2", "--push_minutes", "0.05"])
            self.assertEqual(code, 0)
            order = [o["job"] for o in json.loads((runs / "pod-tracks/chain.json").read_text())["order"]]
            self.assertEqual(order, ["s-stable", "s-B", "s-C", "s-D"])
            a = json.loads((runs / "s-stable/segment.json").read_text())
            self.assertEqual((a["resumed_from_step"], a["finished"]), (0, True))
            for arm in ("s-B", "s-C"):
                seg = json.loads((runs / arm / "segment.json").read_text())
                self.assertTrue(seg["finished"] and seg["branched_from"].endswith("s-stable/ckpt.pt"), arm)
            self.assertEqual(len(list((runs / "s-C/snapshots").glob("*.pt"))), 20)
            self.assertTrue(json.loads((runs / "s-D/merge.json").read_text())["eval"]["full"])
            store = hub_store.open_store(hub)
            self.assertIn("runs/s-D/model.safetensors", set(store.list("runs/s-D")))


if __name__ == "__main__":
    unittest.main()
