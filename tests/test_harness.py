import json
import os
from pathlib import Path
import subprocess
import sys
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
            (root / "kaggle_harness/stage0_run.py").write_text("__REPO_URL__ __CODE_SHA__ __BENCHMARK__ __VLLM__ __RESUME__")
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
            self.assertNotIn("__RESUME__", (folder / "run.py").read_text())

    def test_job_template_renders_runnable_python(self):
        import ast
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "kaggle_harness").mkdir()
            (root / "kaggle_harness/accounts.yaml").write_text(
                "accounts:\n  - name: a\n    username: owner\n    token: KGAT_test\n    phone_verified: true\n")
            real = Path(push_job.__file__).with_name("job_run.py").read_text()
            (root / "kaggle_harness/job_run.py").write_text(real)
            for cmd in (["init", "-q"], ["config", "user.name", "T"], ["config", "user.email", "t@example.com"],
                        ["remote", "add", "origin", "https://example.com/repo.git"], ["add", "."], ["commit", "-qm", "t"]):
                subprocess.run(["git", *cmd], cwd=root, check=True)
            old = push_job.ROOT
            push_job.ROOT = root
            try:
                folder, _, _ = push_job.build_job("a", "data-n", "data.build", ["--track", "N", "--x='q\\"], ["datasets==4.8.5"],
                                                  ["owner/parent"], gpu=False)
            finally:
                push_job.ROOT = old
            script = (folder / "run.py").read_text()
            ast.parse(script)
            self.assertNotIn("__", script.replace("__file__", "").replace("__name__", ""))
            metadata = json.loads((folder / "kernel-metadata.json").read_text())
            self.assertFalse(metadata["enable_gpu"])
            # Run the rendered kernel against the local repo, with no GPU and no pip step.
            (root / "hello.py").write_text("import json, sys; json.dump(sys.argv[1:], open('/dev/stdout', 'w'))")
            subprocess.run(["git", "add", "."], cwd=root, check=True)
            subprocess.run(["git", "commit", "-qm", "hello"], cwd=root, check=True)
            sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
            local = script.replace("https://example.com/repo.git", str(root)).replace(
                push_job.subprocess.check_output(["git", "rev-parse", "HEAD~1"], cwd=root, text=True).strip(), sha)
            local = local.replace('json.loads(\'["datasets==4.8.5"]\')', "[]").replace('"data.build"', '"hello"')
            local = local.replace('"-m", "data.build"', '"-m", "hello"')
            fake = root / "fake_kaggle"
            (fake / "input/parent").mkdir(parents=True)
            run = subprocess.run([sys.executable, "-c", local], env={**os.environ, "JOB_KAGGLE_ROOT": str(fake),
                                 "PATH": "/usr/bin:/bin"}, capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr)
            job = json.loads((fake / "working/job.json").read_text())
            self.assertEqual((job["returncode"], job["code_sha"] != "", job["module"]), (0, True, "hello"))
            self.assertNotIn("machine_shape", metadata)
            self.assertEqual(metadata["kernel_sources"], ["owner/parent"])


if __name__ == "__main__":
    unittest.main()
