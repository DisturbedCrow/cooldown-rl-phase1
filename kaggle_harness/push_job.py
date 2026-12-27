"""Create and push a private Kaggle Stage 0 smoke kernel."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import yaml

ROOT = Path(__file__).resolve().parents[1]


def account(name):
    path = ROOT / "kaggle_harness/accounts.yaml"
    if not path.exists():
        raise SystemExit(f"Missing {path}; copy accounts.example.yaml and fill it in")
    entries = yaml.safe_load(path.read_text())["accounts"]
    matches = [item for item in entries if item["name"] == name]
    if len(matches) != 1:
        raise SystemExit(f"Expected one account named {name}")
    item = matches[0]
    if not item.get("phone_verified") or not item.get("username") or not item.get("token", "").startswith("KGAT_"):
        raise SystemExit("Account needs username, KGAT token, and phone_verified: true")
    return item


def build(account_name, slug, source=None, benchmark=False, vllm=False, resume=False):
    item = account(account_name)
    if subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT, text=True).strip():
        raise SystemExit("Commit and push code before generating a pinned kernel")
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{2,62}", slug):
        raise SystemExit("Slug must be 3–63 lowercase letters, digits, or hyphens")
    folder = ROOT / "runs" / slug
    folder.mkdir(parents=True, exist_ok=False)
    metadata = {
        "id": f"{item['username']}/{slug}", "title": slug,
        "code_file": "run.py", "language": "python", "kernel_type": "script",
        "is_private": True, "enable_gpu": True, "enable_internet": True,
        "machine_shape": "NvidiaTeslaT4", "dataset_sources": [],
        "kernel_sources": [source] if source else [],
    }
    (folder / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    remote = subprocess.check_output(["git", "remote", "get-url", "origin"], cwd=ROOT, text=True).strip()
    script = (ROOT / "kaggle_harness/stage0_run.py").read_text()
    script = script.replace("__REPO_URL__", remote).replace("__CODE_SHA__", sha).replace("__KERNEL_ID__", metadata["id"])
    script = script.replace("__BENCHMARK__", str(benchmark))
    script = script.replace("__VLLM__", str(vllm))
    script = script.replace("__RESUME__", str(resume))
    (folder / "run.py").write_text(script)
    return folder, metadata["id"], item


def build_job(account_name, slug, module, args=(), pip=(), sources=(), gpu=True, datasets=()):
    """Render job_run.py for one stage: pinned SHA, pinned deps, one module invocation."""
    item = account(account_name)
    if subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT, text=True).strip():
        raise SystemExit("Commit and push code before generating a pinned kernel")
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{2,62}", slug):
        raise SystemExit("Slug must be 3–63 lowercase letters, digits, or hyphens")
    if not re.fullmatch(r"[a-z_][a-z0-9_.]*", module):
        raise SystemExit(f"Not a module path: {module}")
    folder = ROOT / "runs" / "kernels" / item["username"] / slug
    folder.mkdir(parents=True, exist_ok=False)
    metadata = {
        "id": f"{item['username']}/{slug}", "title": slug,
        "code_file": "run.py", "language": "python", "kernel_type": "script",
        "is_private": False, "enable_gpu": gpu, "enable_internet": True,  # public: the human asked for every project kernel to be public (2026-12-27)
        "dataset_sources": list(datasets), "kernel_sources": list(sources),
    }
    if gpu:
        metadata["machine_shape"] = "NvidiaTeslaT4"
    (folder / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    remote = subprocess.check_output(["git", "remote", "get-url", "origin"], cwd=ROOT, text=True).strip()
    script = (ROOT / "kaggle_harness/job_run.py").read_text()
    for key, value in {"__REPO_URL__": remote, "__CODE_SHA__": sha, "__KERNEL_ID__": metadata["id"],
                       "__MODULE__": module, "__PIP_LITERAL__": repr(json.dumps(list(pip))),
                       "__ARGS_LITERAL__": repr(json.dumps(list(args)))}.items():
        script = script.replace(key, value)
    (folder / "run.py").write_text(script)
    return folder, metadata["id"], item


def push(folder, item):
    env = {**os.environ, "KAGGLE_API_TOKEN": item["token"]}
    subprocess.run([sys.executable, "-m", "kaggle", "kernels", "push", "-p", str(folder)], env=env, check=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--account", required=True)
    parser.add_argument("--slug", required=True)
    parser.add_argument("--source", help="Previous kernel id for the chain test")
    parser.add_argument("--push", action="store_true")
    parser.add_argument("--benchmark", action="store_true", help="Measure fp16 training throughput on both model configs")
    parser.add_argument("--vllm", action="store_true", help="Probe vLLM generation on T4")
    parser.add_argument("--resume", action="store_true", help="Run one 30-step segment of the checkpoint-resume chain")
    parser.add_argument("--job", metavar="MODULE", help="Render job_run.py to run this module instead of Stage 0")
    parser.add_argument("--job-args", default="[]", help="JSON list of module arguments")
    parser.add_argument("--pip", nargs="*", default=[], help="Pinned requirements to install in the kernel")
    parser.add_argument("--sources", nargs="*", default=[], help="Kernel ids whose outputs are inputs")
    parser.add_argument("--cpu", action="store_true", help="CPU kernel (no GPU quota)")
    parser.add_argument("--datasets", nargs="*", default=[], help="Dataset ids attached as inputs (owner/slug)")
    args = parser.parse_args()
    if args.job:
        folder, kernel_id, item = build_job(args.account, args.slug, args.job, json.loads(args.job_args),
                                            args.pip, args.sources, gpu=not args.cpu, datasets=args.datasets)
        print(kernel_id)
        if args.push:
            push(folder, item)
        return
    folder, kernel_id, item = build(args.account, args.slug, args.source, args.benchmark, args.vllm, args.resume)
    print(kernel_id)
    if args.push:
        env = {**os.environ, "KAGGLE_API_TOKEN": item["token"]}
        subprocess.run([sys.executable, "-m", "kaggle", "kernels", "push", "-p", str(folder)], env=env, check=True)


if __name__ == "__main__":
    main()
