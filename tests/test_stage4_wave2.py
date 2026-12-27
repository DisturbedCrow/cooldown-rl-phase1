"""analysis/stage4_wave2.py helpers: stats, Spearman with ties, the paired reading and the X1 rule on fixture runs."""
import json
import sys
import tempfile
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
import stage4_wave2 as w  # noqa: E402


def run(root, folder, name, pre, final, skipped=0, step=300):
    d = root / "stage4" / folder / name
    d.mkdir(parents=True)
    (d / "segment.json").write_text(json.dumps({"step": step, "finished": step == 300, "skipped": skipped}))
    (d / "eval.jsonl").write_text("".join(json.dumps({"step": s, "pass1": p}) + "\n" for s, p in ((0, pre), (300, final))))


class Wave2Test(unittest.TestCase):
    def test_stats_and_spearman(self):
        st = w.stats([0.1, 0.2, 0.3])
        self.assertAlmostEqual(st["mean"], 0.2)
        self.assertAlmostEqual(st["sd"], 0.1)
        self.assertAlmostEqual(st["ci95"][1] - 0.2, 4.303 * 0.1 / 3 ** 0.5, places=6)
        self.assertAlmostEqual(w.spearman([1, 2, 3, 4], [10, 20, 30, 40]), 1.0)
        self.assertAlmostEqual(w.spearman([1, 2, 3, 4], [4, 3, 2, 1]), -1.0)
        self.assertEqual(w.ranks([5, 1, 5]), [2.5, 1.0, 2.5])

    def test_counting_duplicates_paired_and_x1(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for s, (a, b) in enumerate(((0.70, 0.80), (0.72, 0.85), (0.68, 0.83))):
                run(root, "sweep", f"rl-n-s{s}-A-lr3e-5", 0.2, a)
                run(root, "sweep", f"rl-n-s{s}-B-lr1e-5", 0.6, b)
                run(root, "x1", f"rl-x1-n-s{s}-A-lr3e-5", 0.0, 0.3)
                run(root, "x1", f"rl-x1-n-s{s}-B-lr1e-5", 0.2, 0.25)
            run(root, "azure", "rl-n-s0-A-lr3e-5", 0.2, 0.71)           # a second counted copy: a duplicate
            run(root, "azure", "rl-n-s0-C-lr1e-5", 0.3, 0.9, skipped=4)  # > 1% skipped: not counted
            runs, dups, nc = w.load_runs(root)
            self.assertEqual(len(dups), 1)
            self.assertEqual(dups[0]["kept"], "rl-n-s0-A-lr3e-5@sweep")
            self.assertEqual([n["run"] for n in nc], ["rl-n-s0-C-lr1e-5"])
            table = w.arm_table(runs)
            h = w.h2(table)["A_vs_B"]
            self.assertAlmostEqual(h["stats"]["mean"], ((0.70 - 0.80) + (0.72 - 0.85) + (0.68 - 0.83)) / 3)
            self.assertTrue(h["all_same_sign"])
            x1 = w.x1_reading(runs)
            self.assertEqual(x1["reading"], "persists")  # dA = 0.3 > dB = 0.05 on every seed
            self.assertAlmostEqual(x1["dA_minus_dB_per_seed"][0], 0.25)


if __name__ == "__main__":
    unittest.main()
