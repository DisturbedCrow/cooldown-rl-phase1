"""Stage 1: build tokenized uint16 shards for one track (brief §4.2).

Runs on a Kaggle CPU kernel. Each source is streamed from the Hub at a pinned
revision; each document goes to val or train by a hash of its text, so the two
never share a document and the routing is the same in every build. Documents
are tokenized with the SmolLM2 tokenizer, followed by EOS, and written as
uint16 shards:

    <out>/<track>/train/<source>_<k>.bin   training stream (TokenStream reads these)
    <out>/<track>/val_mix/<source>_<k>.bin 20M held-out tokens of the same mix
    <out>/<track>/val_fwe/fineweb_edu_<k>.bin 5M held-out pure FineWeb-Edu tokens
    <out>/<track>/manifest.json            counts, revisions, sha256 per shard, leak check
    <out>/<track>/samples.jsonl            20 decoded samples per source (for STAGE1.md)

The training reader weights shards by size, so each source's share of the
train tokens is its share of the mix.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tasks import gen  # noqa: E402

TOKENIZER = ("HuggingFaceTB/SmolLM2-135M", "93efa2f097d58c2a74874c7e644dbc9b0cee75a2")
# (hub repo, config, revision, text field)
SOURCES = {
    "fineweb_edu": ("HuggingFaceFW/fineweb-edu", "sample-10BT", "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9"),
    "smollm_fwe_dedup": ("HuggingFaceTB/smollm-corpus", "fineweb-edu-dedup", "3ba9d605774198c5868892d7a8deda78031a781f"),
    "cosmopedia_v2": ("HuggingFaceTB/smollm-corpus", "cosmopedia-v2", "3ba9d605774198c5868892d7a8deda78031a781f"),
    "finemath_4plus": ("HuggingFaceTB/finemath", "finemath-4plus", "e92b25a616738fe95dc186b64dfb19f9c8525594"),
}
# Track N trains 0.8B stable + 0.2B branch tokens per seed and Track S 0.5B per
# branch; the pools are a little larger so a run reuses few windows.
TRACKS = {
    "N": {"train_tokens": 1_200_000_000, "mix": {"fineweb_edu": 0.925, "tasks": 0.075}, "marker": gen.MARKERS["N"]},
    "S": {"train_tokens": 600_000_000, "marker": gen.MARKERS["S"],  # D4 (2026-12-27): FineMath uses #### as a heading
          "mix": {"smollm_fwe_dedup": 0.60, "cosmopedia_v2": 0.20, "finemath_4plus": 0.125, "tasks": 0.075}},
}
VAL_MIX_TOKENS = 20_000_000
VAL_FWE_TOKENS = 5_000_000
SHARD_TOKENS = 100_000_000
VAL_BUCKETS = 4  # of 100: documents whose text hash lands here are held out
TASK_SEED = 0
SAMPLES_PER_SOURCE = 20


def doc_bucket(text):
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "big") % 100


class ShardWriter:
    def __init__(self, folder, prefix, limit, shard_tokens=SHARD_TOKENS):
        import numpy as np
        self.np, self.folder, self.prefix = np, Path(folder), prefix
        self.limit, self.shard_tokens = limit, shard_tokens
        self.folder.mkdir(parents=True, exist_ok=True)
        self.written, self.index, self.chunks, self.buffered, self.files = 0, 0, [], 0, []

    @property
    def full(self):
        return self.written >= self.limit

    def add(self, ids):
        room = self.limit - self.written
        if room <= 0:
            return
        arr = self.np.asarray(ids[:room], dtype=self.np.uint16)
        self.chunks.append(arr)
        self.buffered += len(arr)
        self.written += len(arr)
        if self.buffered >= self.shard_tokens:
            joined = self.np.concatenate(self.chunks)
            while len(joined) >= self.shard_tokens:
                self._flush(joined[:self.shard_tokens])
                joined = joined[self.shard_tokens:]
            self.chunks, self.buffered = [joined], len(joined)
        if self.full:
            self.close()

    def close(self):
        if self.buffered:
            self._flush(self.np.concatenate(self.chunks))
        self.chunks, self.buffered = [], 0

    def _flush(self, ids):
        path = self.folder / f"{self.prefix}_{self.index:03d}.bin"
        arr = ids
        arr.tofile(path)
        self.files.append({"file": str(path.relative_to(self.folder.parent.parent)), "tokens": len(arr),
                           "sha256": hashlib.sha256(arr.tobytes()).hexdigest()})
        self.index += 1


def hub_docs(source):
    from datasets import load_dataset
    repo, config, revision = SOURCES[source]
    data = load_dataset(repo, name=config, split="train", streaming=True, revision=revision)
    for row in data:
        text = row.get("text")
        if text:
            yield text


def task_docs(split, marker=gen.DEFAULT_MARKER):
    for example in gen.stream(TASK_SEED, split, marker=marker):
        yield example["text"], example["question"]


def tokenize_into(tokenizer, docs, writers, route, stats, samples, batch=1000):
    """Tokenize docs and add each to the writer that ``route`` picks; stop when all are full."""
    eos = tokenizer.eos_token_id
    pending = []

    def flush():
        encoded = tokenizer([text for text, _ in pending], add_special_tokens=False)["input_ids"]
        for (text, name), ids in zip(pending, encoded):
            writer = writers.get(name)
            if writer is None or writer.full:
                continue
            writer.add(ids + [eos])
            stats[name]["docs"] += 1
            stats[name]["chars"] += len(text)
            stats[name]["tokens"] += len(ids) + 1
            if len(samples[name]) < SAMPLES_PER_SOURCE * 50:
                samples[name].append(text)
        pending.clear()

    for doc in docs:
        name = route(doc)
        if name is None or writers[name].full:
            if all(w.full for w in writers.values()):
                break
            continue
        pending.append((doc if isinstance(doc, str) else doc[0], name))
        if len(pending) >= batch:
            flush()
            if all(w.full for w in writers.values()):
                break
    if pending:
        flush()
    for writer in writers.values():
        writer.close()
    short = {name: (w.written, w.limit) for name, w in writers.items() if not w.full}
    if short:
        raise SystemExit(f"Source ran out before its quota: {short}")


def _versions():
    found = {}
    for name in ("datasets", "transformers", "tokenizers", "numpy", "huggingface_hub"):
        try:
            found[name] = __import__(name).__version__
        except ImportError:
            found[name] = None
    return found


def build(track, out, scale=1.0, log=print, tokenizer=None):
    spec = TRACKS[track]
    root = Path(out) / track
    if tokenizer is None:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(TOKENIZER[0], revision=TOKENIZER[1])
    assert tokenizer.vocab_size <= 65535 and tokenizer.eos_token_id is not None
    files, counts, all_samples = [], {}, {}
    leak = {"train_questions": 0, "train_questions_not_in_train_split": 0}
    started = time.monotonic()
    for source, share in spec["mix"].items():
        train_quota = int(spec["train_tokens"] * share * scale)
        val_quota = int(VAL_MIX_TOKENS * share * scale)
        writers = {"train": ShardWriter(root / "train", source, train_quota),
                   "val_mix": ShardWriter(root / "val_mix", source, val_quota)}
        if source == "fineweb_edu":
            writers["val_fwe"] = ShardWriter(root / "val_fwe", source, int(VAL_FWE_TOKENS * scale))
        stats = {name: {"docs": 0, "chars": 0, "tokens": 0} for name in writers}
        samples = {name: [] for name in writers}
        if source == "tasks":
            # Train and val come from disjoint hash splits of the question text.
            for split, name in (("train", "train"), ("val", "val_mix")):
                def route(doc, name=name, split=split):
                    if name == "train":
                        leak["train_questions"] += 1
                        leak["train_questions_not_in_train_split"] += gen.split_of(doc[1]) != split
                    return name
                tokenize_into(tokenizer, task_docs(split, spec["marker"]), {name: writers[name]}, route, stats, samples)
        else:
            alternate = [0]

            def route(text):
                if doc_bucket(text) < VAL_BUCKETS:
                    # Fill val_fwe and val_mix alternately from held-out documents.
                    held = [n for n in ("val_fwe", "val_mix") if n in writers and not writers[n].full]
                    if not held:
                        return None
                    alternate[0] += 1
                    return held[alternate[0] % len(held)]
                return "train"
            tokenize_into(tokenizer, hub_docs(source), writers, route, stats, samples)
        for name, writer in writers.items():
            files.extend(writer.files)
            counts[f"{name}/{source}"] = {**stats[name], "written": writer.written}
        rng = random.Random(f"samples-{track}-{source}")
        all_samples[source] = rng.sample(samples["train"], min(SAMPLES_PER_SOURCE, len(samples["train"])))
        log(f"{track}/{source}: {json.dumps({k: v['written'] for k, v in counts.items() if k.endswith(source)})} "
            f"after {time.monotonic() - started:.0f}s")
    if leak["train_questions_not_in_train_split"]:
        raise SystemExit(f"Leak check failed: {leak}")
    manifest = {
        "track": track, "marker": spec["marker"], "scale": scale, "tokenizer": {"repo": TOKENIZER[0], "revision": TOKENIZER[1],
                                                      "vocab_size": tokenizer.vocab_size,
                                                      "eos_token_id": tokenizer.eos_token_id},
        "sources": {s: dict(zip(("repo", "config", "revision"), SOURCES[s])) for s in spec["mix"] if s in SOURCES},
        "tasks": {"seed": TASK_SEED, "split_buckets": {k: [v.start, v.stop] for k, v in gen.SPLIT_BUCKETS.items()},
                  "sizes": {k: [v.start, v.stop] for k, v in gen.PRETRAIN_SIZES.items()}},
        "mix": spec["mix"], "val_doc_buckets": VAL_BUCKETS, "counts": counts, "leak_check": leak,
        "files": files, "seconds": time.monotonic() - started, "versions": _versions(),
    }
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    with (root / "samples.jsonl").open("w") as f:
        for source, texts in all_samples.items():
            for text in texts:
                f.write(json.dumps({"source": source, "text": text[:1500]}) + "\n")
    return manifest


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--track", choices=sorted(TRACKS), required=True)
    p.add_argument("--out", default="/kaggle/working/data")
    p.add_argument("--smoke", action="store_true", help="1/1000 of every quota (about 1M train tokens)")
    args = p.parse_args()
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "true")
    manifest = build(args.track, args.out, scale=1e-3 if args.smoke else 1.0, log=lambda m: print(m, flush=True))
    print(json.dumps({k: manifest[k] for k in ("track", "scale", "counts", "leak_check", "seconds")}, indent=2))


if __name__ == "__main__":
    main()
