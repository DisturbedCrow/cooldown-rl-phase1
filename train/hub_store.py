"""Checkpoint storage shared by hub_push / hub_pull: a Hugging Face model repo, or a local folder for tests.

A run lives under ``runs/<run_name>/`` in one model repo. ``file:///some/dir`` selects
the local-folder store (no network), used by the CPU tests and for dry runs.
Every file of a run folder travels (checkpoint, logs, stdout, snapshots, merge
output, pod logs) except ``*.tmp`` files being written; one push is one Hub
commit, so a 15-minute push cadence stays far below the Hub's commit-rate limit.
The Hub token is read by huggingface_hub from ``HF_TOKEN``; it is never passed on
a command line or written anywhere by this code.
"""
import hashlib
from pathlib import Path
import shutil

SKIP_SUFFIXES = (".tmp",)


def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def run_files(run_dir, exclude=()):
    """Every file under a run folder except *.tmp and names in ``exclude`` (e.g. ("ckpt.pt",))."""
    run_dir = Path(run_dir)
    return sorted(p for p in run_dir.rglob("*") if p.is_file() and not p.name.endswith(SKIP_SUFFIXES)
                  and p.name not in exclude)


class LocalStore:
    def __init__(self, root):
        self.root = Path(root)

    def remote_hashes(self, prefix):
        base = self.root / prefix
        return {str(p.relative_to(self.root)): sha256(p) for p in base.rglob("*") if p.is_file()} if base.exists() else {}

    def upload_many(self, pairs, message=""):
        for local, remote in pairs:
            dst = self.root / remote
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(local, dst)

    def delete(self, remote):
        (self.root / remote).unlink()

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
        from huggingface_hub.errors import EntryNotFoundError
        try:  # list_repo_tree is lazy: the 404 for a folder that does not exist yet comes while iterating
            entries = list(self.api.list_repo_tree(self.repo, path_in_repo=prefix, recursive=True, expand=True))
        except EntryNotFoundError:
            return out
        for e in entries:
            lfs = getattr(e, "lfs", None)
            if getattr(e, "size", None) is not None and lfs is not None:
                out[e.path] = lfs.sha256 if hasattr(lfs, "sha256") else lfs["sha256"]
            elif getattr(e, "size", None) is not None:
                out[e.path] = None  # small non-LFS file: no sha256 from the API, re-upload is cheap
        return out

    def upload_many(self, pairs, message="push"):
        from huggingface_hub import CommitOperationAdd
        ops = [CommitOperationAdd(path_in_repo=remote, path_or_fileobj=str(local)) for local, remote in pairs]
        self.api.create_commit(self.repo, operations=ops, commit_message=message, repo_type="model")

    def delete(self, remote):
        self.api.delete_file(remote, repo_id=self.repo, repo_type="model", commit_message=f"delete {remote}")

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


def push(run_dir, store, run_name=None, exclude=()):
    """Upload a run in one commit; skip files whose sha256 already matches. Returns (uploaded, skipped)."""
    run_dir = Path(run_dir)
    prefix = f"runs/{run_name or run_dir.name}"
    remote = store.remote_hashes(prefix)
    pairs, skipped = [], []
    for path in run_files(run_dir, exclude):
        target = f"{prefix}/{path.relative_to(run_dir).as_posix()}"
        if remote.get(target) is not None and remote[target] == sha256(path):
            skipped.append(target)
            continue
        pairs.append((path, target))
    if pairs:
        store.upload_many(pairs, message=f"push {prefix} ({len(pairs)} files)")
    return [t for _, t in pairs], skipped


def verified(run_dir, store, name, run_name=None):
    """True when the store holds runs/<run>/<name> with the same sha256 as the local file."""
    run_dir = Path(run_dir)
    target = f"runs/{run_name or run_dir.name}/{name}"
    local = run_dir / name
    return local.is_file() and store.remote_hashes(f"runs/{run_name or run_dir.name}").get(target) == sha256(local)


def pull(store, run_name, to):
    """Download every file of runs/<run_name>/ into <to>/; returns the local paths."""
    prefix = f"runs/{run_name}"
    got = []
    for remote in store.list(prefix):
        local = Path(to) / Path(remote).relative_to(prefix)
        store.download(remote, local)
        got.append(local)
    return got
