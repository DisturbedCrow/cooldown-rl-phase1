import importlib.util
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]


class AuditTest(unittest.TestCase):
    def test_every_track_n_spec_passes_the_preflight_audit(self):
        spec = importlib.util.spec_from_file_location("audit_track_n", ROOT / "configs/audit_track_n.py")
        audit = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(audit)
        self.assertEqual(len(audit.audit()), 31)  # 4 sweep + 3 stable + 3 x 8 arms


if __name__ == "__main__":
    unittest.main()
