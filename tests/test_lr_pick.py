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


if __name__ == "__main__":
    unittest.main()
