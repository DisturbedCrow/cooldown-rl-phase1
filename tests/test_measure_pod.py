"""train/measure_pod.py: the pod-M plan runs end to end on tiny checkpoints, skips done models, pushes every result."""
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest import mock

import torch

from tests.test_measure import SIZES, make_arms
from train import measure_pod
from train.hub_store import open_store

TINY = ["--tokenizer", "bytes", "--batches", "1", "--batch_size", "2", "--micro_batch", "2", "--probes", "2",
        "--eig_iters", "2", "--draws", "2", "--entropy_examples", "4", "--entropy_batch", "4", "--task_sizes", SIZES,
        "--task_kinds", "max", "min", "--interp_points", "3", "--density_task_problems", "2",
        "--density_task_max_new", "4", "--device", "cpu"]


class MeasurePodTest(unittest.TestCase):
    def test_list_is_24_models_in_the_dose_spanning_order_and_colab_reverses_it(self):
        order = measure_pod.load_list()
        self.assertEqual(len(order), 24)
        self.assertEqual(len(set(order)), 24)
        self.assertEqual(order[:3], ["s0:D", "s1:D", "s2:D"])
        self.assertEqual(order[-3:], ["s0:C", "s2:C", "s1:C"])
        names = [n for k, n, _, _ in measure_pod.plan(order)]
        self.assertEqual(names[0], "n-s1-C-recheck")
        self.assertEqual(sum(k == "interp" for k, *_ in measure_pod.plan(order)), 3)
        self.assertEqual(sum(n.endswith("-wide") for n in names), 12)
        self.assertEqual(sum(n.endswith("-prereg") for n in names), 9)

    def test_runs_end_to_end_skips_done_models_and_pushes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_arms(root)
            wdir = root / "weights"
            wdir.mkdir()
            d_blob = torch.load(root / "C/ckpt.pt", map_location="cpu", weights_only=False)
            for seed in (0, 1):
                shutil.copy(root / "A/ckpt.pt", wdir / f"n-s{seed}-stable.pt")
                shutil.copy(root / "B/ckpt.pt", wdir / f"n-s{seed}-B.pt")
                shutil.copy(root / "C/ckpt.pt", wdir / f"n-s{seed}-C.pt")
                torch.save(d_blob, wdir / f"n-s{seed}-D.pt")
            lst = root / "list.json"
            lst.write_text(json.dumps({"order": ["s0:D", "s0:B"]}))
            store_dir = root / "store"
            done = {"n-s0-B"}  # pretend Colab already finished s0:B
            with mock.patch.object(measure_pod, "remote_done", side_effect=lambda n: "measure-colab" if n in done else None):
                code = measure_pod.main(["--runs", str(root / "runs"), "--work", str(root / "work"), "--list", str(lst),
                                         "--weights_dir", str(wdir), "--eval_dir", str(root / "data/N/val_mix"),
                                         "--hub_repo", f"file://{store_dir}", "--seeds", "0", "--", *TINY])
            self.assertEqual(code, 0)
            summary = json.loads((root / "runs/pod-measure/measure_pod.json").read_text())
            by = {s["name"]: s for s in summary["steps"]}
            self.assertEqual(by["n-s0-B"]["skipped"], "done: results/stage3/measure-colab/n-s0-B")
            for name in ("n-s1-C-recheck", "n-s0-D", "interp-n-s0", "density-n-s0-A-prereg", "density-n-s0-D-wide"):
                self.assertEqual(by[name]["returncode"], 0, name)
                r = json.loads((root / "runs/measure-pod" / name / "measure.json").read_text())
                self.assertTrue(r["meta"]["finished"], name)
            d = json.loads((root / "runs/measure-pod/n-s0-D/measure.json").read_text())
            self.assertIn("density_both", d["density"]["D"]["val_mix"]["by_sigma"][0])
            wide = json.loads((root / "runs/measure-pod/density-n-s0-C-wide/measure.json").read_text())
            self.assertEqual(wide["density"]["C"]["val_mix"]["sigmas"], [0.03, 0.1, 0.3])
            interp = json.loads((root / "runs/measure-pod/interp-n-s0/measure.json").read_text())
            self.assertEqual(sorted(interp["interpolation"]), ["A->B", "C->B"])
            store = open_store(f"file://{store_dir}")
            self.assertTrue(store.list("runs/measure-pod/n-s0-D"))
            self.assertTrue(store.list("runs/pod-measure"))
            # a second start skips everything this pod already finished
            with mock.patch.object(measure_pod, "remote_done", return_value=None):
                measure_pod.main(["--runs", str(root / "runs"), "--work", str(root / "work"), "--list", str(lst),
                                  "--weights_dir", str(wdir), "--eval_dir", str(root / "data/N/val_mix"),
                                  "--seeds", "0", "--only", "recheck", "list", "--", *TINY])
            again = json.loads((root / "runs/pod-measure/measure_pod.json").read_text())
            self.assertEqual({s["name"]: s.get("skipped") for s in again["steps"]},
                             {"n-s1-C-recheck": "done on this pod", "n-s0-D": "done on this pod", "n-s0-B": None})

    def test_time_guard_stops_before_new_steps(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            lst = root / "list.json"
            lst.write_text(json.dumps({"order": ["s0:D"]}))
            code = measure_pod.main(["--runs", str(root / "runs"), "--work", str(root / "work"), "--list", str(lst),
                                     "--weights_dir", str(root), "--eval_dir", str(root), "--no_remote_check",
                                     "--max_hours", "0", "--seeds", "0"])
            self.assertEqual(code, measure_pod.EXIT["time_guard"])
            summary = json.loads((root / "runs/pod-measure/measure_pod.json").read_text())
            self.assertTrue(all(s.get("skipped") == "time guard" for s in summary["steps"]))


if __name__ == "__main__":
    unittest.main()
