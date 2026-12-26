"""Upload a run folder to runs/<run_name>/ in one Hugging Face model repo (idempotent by sha256).

    python -m train.hub_push /workspace/runs/n-s0-stable --repo <org/name> [--private]
Token: HF_TOKEN in the environment. --repo file:///dir uses a local folder (tests).
"""
import argparse
import json
from pathlib import Path

from train.hub_store import open_store, push


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run_dir")
    p.add_argument("--repo", required=True)
    p.add_argument("--private", action="store_true")
    p.add_argument("--run_name")
    args = p.parse_args()
    uploaded, skipped = push(args.run_dir, open_store(args.repo, private=args.private), args.run_name)
    print(json.dumps({"run": args.run_name or Path(args.run_dir).name, "uploaded": uploaded, "skipped": skipped}))


if __name__ == "__main__":
    main()
