import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
import lr_pick  # noqa: E402


def fake_run(folder, losses, final, nonfinite=0, step_tokens=131072):
    folder.mkdir(parents=True)
    lines = ["step,tokens,lr,loss,grad_norm,tok_per_s,mem_gb"]
    lines += [f"{i + 1},{(i + 1) * step_tokens},0.001,{l},1.0,170000,18" for i, l in enumerate(losses)]
    (folder / "train_log.csv").write_text("\n".join(lines) + "\n")
    (folder / "eval.jsonl").write_text(json.dumps({"tokens": 0, "val_mix": 11.0}) + "\n" +
                                       json.dumps({"final": True, "full": True, "val_mix": final}) + "\n")
    (folder / "segment.json").write_text(json.dumps({"nonfinite": nonfinite, "finished": True}))


def decreasing(n=200, start=10.0, end=4.0):
    return [start - (start - end) * i / (n - 1) for i in range(n)]


class LrPickTest(unittest.TestCase):
    def test_picks_largest_stable_lr(self):
        with tempfile.TemporaryDirectory() as tmp:
            r = Path(tmp)
            fake_run(r / "n-sweep-lr1e-3-s0", decreasing(), 4.00)
            fake_run(r / "n-sweep-lr2e-3-s0", decreasing(), 3.95)
            spiky = decreasing()
            spiky[150] = 9.0  # a spike after warmup: rule 2 fails
            fake_run(r / "n-sweep-lr4e-3-s0", spiky, 3.90)
            fake_run(r / "n-sweep-lr1e-3-s1", decreasing(), 4.01)
            out = lr_pick.pick(r)
            self.assertFalse(out["runs"]["0.004"]["rule2_no_spike"])
            self.assertEqual(out["pick"], 2e-3)
            self.assertEqual(out["tolerance"], 0.02)

    def test_tolerance_widens_with_seed_noise_and_drift_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            r = Path(tmp)
            fake_run(r / "n-sweep-lr1e-3-s0", decreasing(), 4.00)
            fake_run(r / "n-sweep-lr2e-3-s0", decreasing(), 3.80)
            base = decreasing()
            drifting = base[:160] + [6.0] * 40  # final 20% (6.0) above the preceding 20% (mean ~5.8): rule 4 fails
            fake_run(r / "n-sweep-lr4e-3-s0", drifting, 3.79)
            fake_run(r / "n-sweep-lr1e-3-s1", decreasing(), 4.20)  # 5% seed noise -> tolerance 15%
            out = lr_pick.pick(r)
            self.assertAlmostEqual(out["tolerance"], 0.15, places=6)
            self.assertFalse(out["runs"]["0.004"]["rule4_no_upward_drift"])
            self.assertTrue(out["runs"]["0.001"]["rule3_within_tolerance"])
            self.assertEqual(out["pick"], 2e-3)

    def test_nonfinite_steps_over_one_percent_fail(self):
        with tempfile.TemporaryDirectory() as tmp:
            r = Path(tmp)
            for name in ("n-sweep-lr1e-3-s0", "n-sweep-lr2e-3-s0"):
                fake_run(r / name, decreasing(), 4.0)
            # Within 2% of the others, so only the non-finite rule can reject it: 3/200 = 1.5% > 1%.
            fake_run(r / "n-sweep-lr4e-3-s0", decreasing(), 3.95, nonfinite=3)
            out = lr_pick.pick(r)
            self.assertFalse(out["runs"]["0.004"]["rule1_nonfinite_ok"])
            self.assertEqual(out["pick"], 2e-3)

    def test_a_spiking_run_with_the_lowest_loss_does_not_set_the_bar(self):
        # Clause-3 amendment (2026-12-27 01:10 IST): 4e-3 spikes (fails clause 2) but ends lowest. Under the old
        # wording its 3.50 would set the bar and reject 1e-3 (4.00) and 2e-3 (3.95), forcing a re-sweep.
        with tempfile.TemporaryDirectory() as tmp:
            r = Path(tmp)
            fake_run(r / "n-sweep-lr1e-3-s0", decreasing(), 4.00)
            fake_run(r / "n-sweep-lr2e-3-s0", decreasing(), 3.95)
            spiky = decreasing()
            spiky[150] = 9.0
            fake_run(r / "n-sweep-lr4e-3-s0", spiky, 3.50)
            fake_run(r / "n-sweep-lr1e-3-s1", decreasing(), 4.01)
            out = lr_pick.pick(r)
            self.assertFalse(out["runs"]["0.004"]["rule2_no_spike"])
            self.assertEqual(out["best_final_val_mix"], 3.95, "the bar must come from a run passing clauses 1, 2, 4")
            self.assertTrue(out["runs"]["0.001"]["rule3_within_tolerance"], "1e-3 is within 2% of 3.95")
            self.assertEqual(out["pick"], 2e-3)

    def test_no_eligible_run_means_no_pick(self):
        with tempfile.TemporaryDirectory() as tmp:
            r = Path(tmp)
            for name in ("n-sweep-lr1e-3-s0", "n-sweep-lr2e-3-s0", "n-sweep-lr4e-3-s0"):
                spiky = decreasing()
                spiky[150] = 9.0  # 9.0 > 1.5 x running min (~5.5): clause 2 fails
                fake_run(r / name, spiky, 4.0)
            out = lr_pick.pick(r)
            self.assertIsNone(out["best_final_val_mix"])
            self.assertIsNone(out["pick"])
            self.assertIn("rerun the sweep", out["action"])


if __name__ == "__main__":
    unittest.main()
