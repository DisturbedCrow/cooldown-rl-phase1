"""Download runs/<run_name>/ from the checkpoint repo into a local folder.

    python -m train.hub_pull --repo <org/name> --run n-s0-stable --to /workspace/runs/n-s0-stable
"""
import argparse
import json

from train.hub_store import open_store, pull


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repo", required=True)
    p.add_argument("--run", required=True)
    p.add_argument("--to", required=True)
    args = p.parse_args()
    got = pull(open_store(args.repo), args.run, args.to)
    print(json.dumps({"run": args.run, "files": [str(g) for g in got]}))
    if not got:
        raise SystemExit(f"runs/{args.run} is empty or missing in {args.repo}")


if __name__ == "__main__":
    main()
