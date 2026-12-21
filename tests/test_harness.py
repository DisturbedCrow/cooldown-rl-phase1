import json
from pathlib import Path
import subprocess
import tempfile
import unittest

from kaggle_harness import push_job


class HarnessTest(unittest.TestCase):
    def test_private_pinned_chain_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "kaggle_harness").mkdir()
            (root / "kaggle_harness/accounts.yaml").write_text(
                "accounts:\n  - name: a\n    username: owner\n    token: KGAT_test\n    phone_verified: true\n")
            (root / "kaggle_harness/stage0_run.py").write_text("__REPO_URL__ __CODE_SHA__ __BENCHMARK__ __VLLM__")
            subprocess.run(["git", "init", "-q"], cwd=root, check=True)
            subprocess.run(["git", "config", "user.name", "Test"], cwd=root, check=True)
            subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=root, check=True)
            subprocess.run(["git", "remote", "add", "origin", "https://example.com/repo.git"], cwd=root, check=True)
            subprocess.run(["git", "add", "."], cwd=root, check=True)
            subprocess.run(["git", "commit", "-qm", "test"], cwd=root, check=True)
            old = push_job.ROOT
            push_job.ROOT = root
            try:
                folder, kernel_id, _ = push_job.build("a", "smoke-123", "owner/parent", True)
            finally:
                push_job.ROOT = old
            metadata = json.loads((folder / "kernel-metadata.json").read_text())
            self.assertEqual(kernel_id, "owner/smoke-123")
            self.assertTrue(metadata["is_private"])
            self.assertEqual(metadata["machine_shape"], "NvidiaTeslaT4")
            self.assertEqual(metadata["kernel_sources"], ["owner/parent"])
            self.assertIn("https://example.com/repo.git", (folder / "run.py").read_text())
            self.assertIn(" True", (folder / "run.py").read_text())
            self.assertNotIn("__VLLM__", (folder / "run.py").read_text())


if __name__ == "__main__":
    unittest.main()
