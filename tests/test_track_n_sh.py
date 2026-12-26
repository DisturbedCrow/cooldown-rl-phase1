"""runpod/track_n.sh refuses to start without its environment and never echoes a token (xtrace comes later)."""
from pathlib import Path
import subprocess
import unittest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "runpod/track_n.sh"


class TrackNShTest(unittest.TestCase):
    def test_missing_env_stops_before_anything_runs(self):
        env = {"PATH": "/usr/bin:/bin", "CODE_SHA": "abc", "POD_PLAN": "launch1", "POD_TAG": "t",
               "HUB_REPO": "x/y", "HF_TOKEN": "hf_SECRET_VALUE"}  # KAGGLE_API_TOKEN missing
        out = subprocess.run(["bash", str(SCRIPT)], env=env, capture_output=True, text=True)
        self.assertEqual(out.returncode, 2)
        self.assertIn("MISSING ENV KAGGLE_API_TOKEN", out.stderr)
        self.assertNotIn("hf_SECRET_VALUE", out.stdout + out.stderr)

    def test_no_traced_line_mentions_a_token_variable(self):
        lines = SCRIPT.read_text().splitlines()
        start = next(i for i, l in enumerate(lines) if l.strip() == "set -x")
        traced = [l for l in lines[start:] if not l.lstrip().startswith("#")]
        self.assertEqual([l for l in traced if "TOKEN" in l], [], "xtrace would print the expanded secret")


if __name__ == "__main__":
    unittest.main()
