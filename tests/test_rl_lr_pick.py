"""analysis/rl_lr_pick.py applies RL_LR_PREREG.md mechanically."""
import json
from pathlib import Path
import tempfile
import unittest

from analysis import rl_lr_pick


def fake_run(root, seed, arm, lr, p0, p300, steps=300, skipped=0):
    d = Path(root) / f"part/rl-n-s{seed}-{arm}-lr{lr}"
    d.mkdir(parents=True)
    (d / "segment.json").write_text(json.dumps({"step": steps, "skipped": skipped, "finished": steps == 300}))
    evals = [{"step": 0, "pass1": p0, "pass8": p0 + 0.2, "pass1_greedy": p0 + 0.1}]
    if steps == 300:
        evals.append({"step": 300, "pass1": p300, "pass8": p300 + 0.1, "pass1_greedy": p300 + 0.05})
    (d / "eval.jsonl").write_text("".join(json.dumps(e) + "\n" for e in evals))
    (d / "steps.jsonl").write_text("".join(json.dumps({"step": s, "step_s": 15.0, "zero_adv_group_frac": 0.25,
                                                       "kl": 0.01, "entropy": 0.5, "skipped": 0}) + "\n"
                                           for s in range(1, steps + 1)))


class PickTest(unittest.TestCase):
    def test_pick_rule(self):
        with tempfile.TemporaryDirectory() as tmp:
            for s in (0, 1, 2):
                fake_run(tmp, s, "A", "3e-6", 0.2, 0.30)
                fake_run(tmp, s, "A", "1e-5", 0.2, 0.50 + 0.01 * s)
                fake_run(tmp, s, "A", "3e-5", 0.2, 0.90, skipped=4 if s == 1 else 0)  # 4 > 1% of 300: not counted
                fake_run(tmp, s, "B", "3e-6", 0.7, 0.80)
                fake_run(tmp, s, "B", "1e-5", 0.7, 0.85 if s else 0.86, steps=300 if s != 2 else 120)  # unfinished
                fake_run(tmp, s, "B", "3e-5", 0.7, 0.75)
            r = rl_lr_pick.pick(rl_lr_pick.find_runs([tmp]))
            self.assertEqual(r["by_arm"]["A"]["pick"], 1e-5, "3e-5 is best but a seed skipped >1% of steps")
            self.assertEqual(r["by_arm"]["B"]["pick"], 3e-6, "1e-5 has an unfinished seed, so it is ineligible")
            row = next(x for x in r["runs"] if x["run"] == "rl-n-s0-A-lr1e-5")
            self.assertAlmostEqual(row["delta_pass1"], 0.3)
            self.assertAlmostEqual(row["headroom_norm_gain"], 0.3 / 0.8)
            self.assertAlmostEqual(row["mean_mixed_group_frac"], 0.75)
            paired = r["paired_B_minus_A"]["3e-06"]
            self.assertEqual(len(paired["per_seed"]), 3)
            self.assertAlmostEqual(paired["mean_delta_diff"], 0.1 - 0.1)

    def test_no_eligible_lr_stops(self):
        with tempfile.TemporaryDirectory() as tmp:
            for s in (0, 1):
                fake_run(tmp, s, "A", "1e-5", 0.2, 0.5)
            r = rl_lr_pick.pick(rl_lr_pick.find_runs([tmp]))
            self.assertIsNone(r["by_arm"]["A"]["pick"])
            self.assertIn("stop and report", r["by_arm"]["A"]["reason"])


if __name__ == "__main__":
    unittest.main()
