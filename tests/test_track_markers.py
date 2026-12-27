"""Per-track answer marker (D4): Track N keeps ####, Track S uses 'Final answer:'; the verifier reads it from the task config."""
import json
from pathlib import Path
import random
import unittest

from data import build
from rl import grpo, problems as P
from tasks import gen, verify

ROOT = Path(__file__).resolve().parents[1]


class TrackMarkerTest(unittest.TestCase):
    def test_tracks_and_examples(self):
        self.assertEqual(build.TRACKS["N"]["marker"], "####")
        self.assertEqual(build.TRACKS["S"]["marker"], "Final answer:")
        q, steps, a = gen.make("mul", random.Random(0), 3)
        self.assertTrue(gen.format_example(q, steps, a).endswith(f"\n#### {a}"), "the default stays Track N's")
        s = gen.format_example(q, steps, a, "Final answer:")
        self.assertTrue(s.endswith(f"\nFinal answer: {a}"))
        self.assertNotIn("####", s)
        ex = next(gen.stream(0, "train", marker="Final answer:"))
        self.assertIn("\nFinal answer: ", ex["text"])
        n = next(gen.stream(0, "train"))
        self.assertEqual(n["question"], ex["question"], "the marker changes no question, so splits are unchanged")

    def test_verifier_reads_only_its_marker(self):
        self.assertEqual(verify.reward("A: 2 3\nFinal answer: 6", "6", "Final answer:"), 1.0)
        self.assertEqual(verify.reward("A: 2 3\nFinal answer: 6", "6"), 0.0, "Track N's verifier ignores the S marker")
        self.assertEqual(verify.reward("#### Explanation:\nFinal answer: 6", "6", "Final answer:"), 1.0)
        self.assertEqual(verify.reward("A: x\n#### 6", "6"), 1.0)
        self.assertEqual(verify.reward("Final answer: 7", "6", "Final answer:"), 0.1)

    def test_track_n_configs_still_use_hashes_and_keep_their_bytes(self):
        for name in ("task_config_track_n.json", "task_config_x1.json"):
            path = ROOT / "configs/stage4" / name
            before = path.read_bytes()
            cfg = P.load_task_config(path)
            self.assertEqual(P.marker_of(cfg), "####", name)
            self.assertNotIn("marker", cfg, "a Track N config gains no field (its run identity is unchanged)")
            self.assertEqual(path.read_bytes(), before)
        self.assertIs(grpo.REWARD_FN, verify.reward)

    def test_unknown_marker_is_refused(self):
        with self.assertRaises(SystemExit):
            P.load_task_config({"tasks": [{"kind": "mul", "size": 3}], "marker": "Answer:"})
        cfg = P.load_task_config({"tasks": [{"kind": "mul", "size": 3}], "marker": "Final answer:"})
        self.assertEqual(P.marker_of(cfg), "Final answer:")


if __name__ == "__main__":
    unittest.main()
