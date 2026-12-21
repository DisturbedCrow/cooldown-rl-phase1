"""Poll one Kaggle kernel and download its outputs."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import time

from push_job import account, ROOT


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--account", required=True)
    p.add_argument("--kernel", required=True)
    p.add_argument("--interval", type=int, default=60)
    args = p.parse_args()
    item = account(args.account)
    env = {**os.environ, "KAGGLE_API_TOKEN": item["token"]}
    for _ in range(720):
        status = subprocess.run([sys.executable, "-m", "kaggle", "kernels", "status", args.kernel],
                                env=env, capture_output=True, text=True, check=False)
        message = (status.stdout + status.stderr).strip()
        print(message, flush=True)
        if status.returncode == 0 and "complete" in message.lower():
            dest = ROOT / "runs" / args.kernel.replace("/", "_")
            dest.mkdir(parents=True, exist_ok=True)
            subprocess.run([sys.executable, "-m", "kaggle", "kernels", "output", args.kernel,
                            "-p", str(dest)], env=env, check=True)
            return
        if "error" in message.lower() or "cancel" in message.lower():
            dest = ROOT / "runs" / args.kernel.replace("/", "_")
            dest.mkdir(parents=True, exist_ok=True)
            subprocess.run([sys.executable, "-m", "kaggle", "kernels", "output", args.kernel,
                            "-p", str(dest)], env=env, check=False)
            raise SystemExit(f"Kernel failed; inspect output in {dest}: {message}")
        time.sleep(args.interval)
    raise SystemExit("Polling timed out")


if __name__ == "__main__":
    main()
