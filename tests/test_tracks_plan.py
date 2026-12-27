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
            import hashlib
            files = [{"file": f"S/{split}/{split}_000.bin",
                      "sha256": hashlib.sha256((root / "data/S" / split / f"{split}_000.bin").read_bytes()).hexdigest()}
                     for split in ("train", "val_mix")]
            (root / "data/S/manifest.json").write_text(json.dumps({"files": files}))  # as data/build.py writes it
            runs = root / "runs"
            (stable,) = [j for j in runpod_chain.load_jobs("tracks", 0, None, rehearsal=True) if j["name"] == "s-stable"]
            cfg = pretrain.default_config(**stable["config"])
            cfg["data_dir"] = str(root / "data/S/train")
            pretrain.train(cfg, runs / "_converted/track_s/ckpt", max_steps_this_segment=0, device="cpu", log_every=0)
            # the conversion ran against the first Track S build: its data_id differs from the data this pod uses
            import torch
            ck = runs / "_converted/track_s/ckpt/ckpt.pt"
            blob = torch.load(ck, map_location="cpu", weights_only=False)
            blob["config"]["data_id"] = "old-build"
            torch.save(blob, ck)
            hub = f"file://{root / 'hub'}"
            code = runpod_chain.main(["--plan", "tracks", "--rehearsal", "--hub_repo", hub, "--data_dir",
                                      str(root / "data/S"), "--runs", str(runs), "--pod_tag", "tracks",
                                      "--poll_seconds", "0.2", "--push_minutes", "0.05"])
            self.assertEqual(code, 0)
            order = [o["job"] for o in json.loads((runs / "pod-tracks/chain.json").read_text())["order"]]
            self.assertEqual(order, ["s-stable", "s-B", "s-C", "s-D"])
            a = json.loads((runs / "s-stable/segment.json").read_text())
            self.assertEqual((a["resumed_from_step"], a["finished"]), (0, True))
            self.assertEqual(json.loads((runs / "s-stable/restamp.json").read_text())["old_data_id"], "old-build")
            for arm in ("s-B", "s-C"):
                seg = json.loads((runs / arm / "segment.json").read_text())
                self.assertTrue(seg["finished"] and seg["branched_from"].endswith("s-stable/ckpt.pt"), arm)
            self.assertEqual(len(list((runs / "s-C/snapshots").glob("*.pt"))), 20)
            self.assertTrue(json.loads((runs / "s-D/merge.json").read_text())["eval"]["full"])
            store = hub_store.open_store(hub)
            self.assertIn("runs/s-D/model.safetensors", set(store.list("runs/s-D")))

            # --plan tracks_c2 (the C_S re-run) on a new machine: s-stable comes from the repo, s-C is not touched
            s_c_before = sorted(store.list("runs/s-C"))
            runs2 = root / "runs2"
            code = runpod_chain.main(["--plan", "tracks_c2", "--rehearsal", "--hub_repo", hub, "--data_dir",
                                      str(root / "data/S"), "--runs", str(runs2), "--pod_tag", "tracks-c2",
                                      "--poll_seconds", "0.2", "--push_minutes", "0.05",
                                      "--measure_minutes", "0", "--calibrate_minutes", "0"])
            self.assertEqual(code, 0)
            order = [o["job"] for o in json.loads((runs2 / "pod-tracks-c2/chain.json").read_text())["order"]]
            self.assertEqual(order, ["s-C-r2", "s-D-r2"])
            seg = json.loads((runs2 / "s-C-r2/segment.json").read_text())
            self.assertTrue(seg["finished"] and seg["branched_from"].endswith("s-stable/ckpt.pt"))
            cfg_c = json.loads((runs / "s-C/job_config.json").read_text())
            cfg_r2 = json.loads((runs2 / "s-C-r2/job_config.json").read_text())
            self.assertEqual({k: v for k, v in cfg_c.items() if k != "data_dir"},
                             {k: v for k, v in cfg_r2.items() if k != "data_dir"}, "same recipe as s-C")
            self.assertTrue(json.loads((runs2 / "s-D-r2/merge.json").read_text())["eval"]["full"])
            self.assertIn("runs/s-D-r2/model.safetensors", set(store.list("runs/s-D-r2")))
            self.assertEqual(sorted(store.list("runs/s-C")), s_c_before, "the diverged s-C record is unchanged")
            paths = runpod_chain.arm_paths(runpod_chain.Ctx(runpod_chain.parse(
                ["--plan", "tracks_c2", "--runs", str(runs2)]), store, None, None), "s", names=runpod_chain.TRACK_S_RERUN)
            self.assertEqual((paths["C"].parent.name, paths["D"].name), ("s-C-r2", "s-D-r2"))


if __name__ == "__main__":
    unittest.main()


class RestampTest(unittest.TestCase):
    def test_only_a_step_zero_checkpoint_is_restamped(self):
        import torch
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "data/S/train").mkdir(parents=True)
            (root / "data/S/manifest.json").write_text(json.dumps({"files": [{"file": "S/train/x.bin", "sha256": "ab"}]}))
            for step, expect in ((0, True), (5, False)):
                folder = root / f"ck{step}"
                folder.mkdir()
                torch.save({"step": step, "config": {"data_id": "old"}}, folder / "ckpt.pt")
                out = runpod_chain.restamp_step0(folder, root / "data/S/train")
                self.assertEqual(out is not None, expect, step)
                got = torch.load(folder / "ckpt.pt", weights_only=False)["config"]["data_id"]
                self.assertEqual(got != "old", expect, step)
