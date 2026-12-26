"""Kaggle kernel template for every stage after Stage 0 (rendered by push_job.py).

Clones the repository at a pinned SHA, installs pinned dependencies, runs one
module with fixed arguments, and records what ran in /kaggle/working/job.json.
The exit code is the module's, so a failed stage shows as a failed kernel.
"""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

start = time.monotonic()
kaggle = Path(os.environ.get("JOB_KAGGLE_ROOT", "/kaggle"))  # overridden only by the local test
out = kaggle / "working"
out.mkdir(parents=True, exist_ok=True)
code = kaggle / "temp/code"
subprocess.run(["git", "clone", "--quiet", "__REPO_URL__", str(code)], check=True)
subprocess.run(["git", "checkout", "--quiet", "__CODE_SHA__"], cwd=code, check=True)
pip = json.loads(__PIP_LITERAL__)
if pip:
    subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", *pip], check=True)
args = json.loads(__ARGS_LITERAL__)
job = {"kernel_id": "__KERNEL_ID__", "code_sha": "__CODE_SHA__", "module": "__MODULE__", "args": args,
       "pip": pip, "nvidia_smi": subprocess.run(
           ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
           capture_output=True, text=True, check=False).stdout.strip() if shutil.which("nvidia-smi") else None,
       "inputs": sorted(str(p) for p in (kaggle / "input").glob("*/*"))[:50]}
(out / "job.json").write_text(json.dumps(job, indent=2) + "\n")
result = subprocess.run([sys.executable, "-m", "__MODULE__", *args], cwd=code)
job.update(returncode=result.returncode, elapsed_seconds=time.monotonic() - start)
(out / "job.json").write_text(json.dumps(job, indent=2) + "\n")
print(json.dumps(job))
sys.exit(result.returncode)
