"""Checkpoint storage shared by hub_push / hub_pull: a Hugging Face model repo, or a local folder for tests.

A run lives under ``runs/<run_name>/`` in one model repo. ``file:///some/dir`` selects
the local-folder store (no network), used by the CPU tests and for dry runs.
The Hub token is read by huggingface_hub from ``HF_TOKEN``; it is never passed on
a command line or written anywhere by this code.
"""
import hashlib
from pathlib import Path
import shutil

RUN_FILES = ("ckpt.pt", "ckpt.json", "config.json", "eval.jsonl", "train_log.csv", "segment.json")


def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def run_files(run_dir):
    """The files of a run that travel: RUN_FILES that exist, plus snapshots/*."""
    run_dir = Path(run_dir)
    files = [run_dir / name for name in RUN_FILES if (run_dir / name).is_file()]
    files += sorted(p for p in (run_dir / "snapshots").glob("*") if p.is_file()) if (run_dir / "snapshots").is_dir() else []
    return files


class LocalStore:
    def __init__(self, root):
        self.root = Path(root)

    def remote_hashes(self, prefix):
        base = self.root / prefix
        return {str(p.relative_to(self.root)): sha256(p) for p in base.rglob("*") if p.is_file()} if base.exists() else {}

    def upload(self, local, remote):
        dst = self.root / remote
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(local, dst)

    def list(self, prefix):
        return sorted(self.remote_hashes(prefix))

    def download(self, remote, local):
        Path(local).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(self.root / remote, local)


class HubStore:
    def __init__(self, repo, private=True):
        from huggingface_hub import HfApi
        self.api, self.repo = HfApi(), repo
        self.api.create_repo(repo, repo_type="model", private=private, exist_ok=True)

    def remote_hashes(self, prefix):
        out = {}
        try:
            entries = self.api.list_repo_tree(self.repo, path_in_repo=prefix, recursive=True, expand=True)
        except Exception:  # the folder does not exist yet
            return out
        for e in entries:
            lfs = getattr(e, "lfs", None)
            if getattr(e, "size", None) is not None and lfs is not None:
                out[e.path] = lfs.sha256 if hasattr(lfs, "sha256") else lfs["sha256"]
            elif getattr(e, "size", None) is not None:
                out[e.path] = None  # small non-LFS file: no sha256 from the API, re-upload is cheap
        return out

    def upload(self, local, remote):
        self.api.upload_file(path_or_fileobj=str(local), path_in_repo=remote, repo_id=self.repo, repo_type="model")

    def list(self, prefix):
        return sorted(self.remote_hashes(prefix))

    def download(self, remote, local):
        from huggingface_hub import hf_hub_download
        Path(local).parent.mkdir(parents=True, exist_ok=True)
        cached = hf_hub_download(self.repo, remote, repo_type="model")
        shutil.copyfile(cached, local)


def open_store(repo, private=True):
    if repo.startswith("file://"):
        return LocalStore(repo[len("file://"):])
    return HubStore(repo, private=private)


def push(run_dir, store, run_name=None):
    """Upload a run; skip files whose sha256 already matches. Returns (uploaded, skipped) remote paths."""
    run_dir = Path(run_dir)
    prefix = f"runs/{run_name or run_dir.name}"
    remote = store.remote_hashes(prefix)
    uploaded, skipped = [], []
    for path in run_files(run_dir):
        target = f"{prefix}/{path.relative_to(run_dir).as_posix()}"
        if remote.get(target) is not None and remote[target] == sha256(path):
            skipped.append(target)
            continue
        store.upload(path, target)
        uploaded.append(target)
    return uploaded, skipped


def pull(store, run_name, to):
    """Download every file of runs/<run_name>/ into <to>/; returns the local paths."""
    prefix = f"runs/{run_name}"
    got = []
    for remote in store.list(prefix):
        local = Path(to) / Path(remote).relative_to(prefix)
        store.download(remote, local)
        got.append(local)
    return got
