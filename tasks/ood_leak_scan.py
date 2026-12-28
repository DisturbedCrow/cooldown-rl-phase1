"""Leak scan for the Phase 1.5 OOD task kinds (W0.8; PREREG W4): does any OOD question pattern occur in pretraining?

    python -m tasks.ood_leak_scan --out <json> [--task_shard N/train/tasks_000.bin] [--fwe_docs 1082440]
                                  [--regen_docs 987073]

Pattern of a kind = its question as it opens a training/eval example: a line starting ``Q: `` followed by the
kind's question form (``QUESTION``). Rule (PREREG W4): 0 occurrences in the pretraining task data, and in at most
0.01% of the FineWeb-Edu documents. A looser form without ``Q:`` (``LOOSE``) is reported beside it, never gating.

Sources scanned (each optional):
- ``--regen_docs``: the Track N task documents regenerated exactly as data/build.py writes them
  (``tasks.gen.stream(TASK_SEED, "train")``, the manifest's 987,073 documents);
- ``--task_shard``: the actual Stage 1 task shard (uint16 tokens), split at EOS and decoded with the pinned tokenizer;
- ``--fwe_docs``: the first N documents of FineWeb-Edu sample-10BT at the pinned revision (data/build.hub_docs; the
  Track N train + val documents are the first 1,082,440 of the stream).
"""
import argparse
import itertools
import json
from pathlib import Path
import re
import time

ROOT = Path(__file__).resolve().parents[1]
QUESTION = {"gcd": r"gcd \d+ \d+", "base": r"\d+ in base \d", "mod": r"\d+ mod \d+", "reverse": r"reverse \d+(?: \d+)+",
            "dedupe": r"distinct \d(?: \d)+"}
PATTERNS = {k: re.compile(r"(?m)^Q: " + rx) for k, rx in QUESTION.items()}
LOOSE = {k: re.compile(r"\b" + rx) for k, rx in QUESTION.items()}
FWE_MAX_FRAC = 1e-4  # 0.01%


def scan(texts):
    docs = 0
    hits = {k: 0 for k in QUESTION}
    loose = {k: 0 for k in QUESTION}
    examples = {k: [] for k in QUESTION}
    for text in texts:
        docs += 1
        for k in QUESTION:
            if PATTERNS[k].search(text):
                hits[k] += 1
                if len(examples[k]) < 3:
                    examples[k].append(text[:200])
            if LOOSE[k].search(text):
                loose[k] += 1
    return {"documents": docs, "docs_with_question_pattern": hits, "docs_with_loose_pattern": loose,
            "examples": examples}


def shard_texts(path, tokenizer, eos=0, chunk=2_000_000):
    import numpy as np
    tokens = np.memmap(path, dtype=np.uint16, mode="r")
    carry = np.zeros(0, dtype=np.uint16)
    for start in range(0, len(tokens), chunk):
        block = np.concatenate([carry, tokens[start:start + chunk]])
        ends = np.flatnonzero(block == eos)
        if len(ends) == 0:
            carry = block
            continue
        docs = np.split(block[:ends[-1]], ends[:-1] + 1) if len(ends) > 1 else [block[:ends[-1]]]
        texts = tokenizer.batch_decode([d[d != eos].tolist() for d in docs], skip_special_tokens=True)
        yield from texts
        carry = block[ends[-1] + 1:]
    if len(carry):
        yield tokenizer.decode(carry.tolist(), skip_special_tokens=True)


def verdict(results):
    out = {}
    for k in QUESTION:
        tasks_zero = all(results[s]["docs_with_question_pattern"][k] == 0 for s in ("regen", "task_shard") if s in results)
        fwe = results.get("fwe")
        frac = fwe["docs_with_question_pattern"][k] / fwe["documents"] if fwe and fwe["documents"] else None
        out[k] = {"task_data_zero": tasks_zero, "fwe_frac": frac,
                  "pass": tasks_zero and (frac is None or frac <= FWE_MAX_FRAC)}
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out", required=True)
    p.add_argument("--regen_docs", type=int, default=0)
    p.add_argument("--task_shard")
    p.add_argument("--fwe_docs", type=int, default=0)
    p.add_argument("--fetch_task_shard", action="store_true",
                   help="download N/train/tasks_000.bin from the Stage 1 data kernel output (needs KAGGLE_API_TOKEN)")
    args = p.parse_args(argv)
    results, t0 = {}, time.time()
    out_path = Path(args.out).expanduser()
    if out_path.is_dir() or not out_path.suffix:  # a queue cmd job passes its output folder
        out_path = out_path / "leak_scan.json"
    if args.fetch_task_shard:
        import subprocess
        import sys
        dest = Path.home() / "p15data/stage1-n"
        tools_py = __import__("os").environ.get("P15_TOOLS_PY", str(Path.home() / "venv-tools/bin/python"))
        subprocess.run([tools_py if Path(tools_py).exists() else sys.executable, "-m", "kaggle", "kernels", "output", "vivekgupta008/cooldown-phase1-s1-data-n/1",
                        "-p", str(dest), "--file-pattern", r".*N/train/tasks_000\.bin$", "-q"], check=True)
        args.task_shard = str(next(dest.rglob("tasks_000.bin")))
    if args.regen_docs:
        import sys
        sys.path.insert(0, str(ROOT))
        from data.build import task_docs
        results["regen"] = scan(text for text, _ in itertools.islice(task_docs("train"), args.regen_docs))
        print("regen", results["regen"]["docs_with_question_pattern"], flush=True)
    if args.task_shard:
        from train.load import load_tokenizer
        tok = load_tokenizer()
        results["task_shard"] = {**scan(shard_texts(args.task_shard, tok, tok.eos_token_id)), "path": args.task_shard}
        print("task_shard", results["task_shard"]["documents"], results["task_shard"]["docs_with_question_pattern"], flush=True)
    if args.fwe_docs:
        from data.build import hub_docs
        results["fwe"] = scan(itertools.islice(hub_docs("fineweb_edu"), args.fwe_docs))
        print("fwe", results["fwe"]["documents"], results["fwe"]["docs_with_question_pattern"], flush=True)
    out = {"patterns": {k: PATTERNS[k].pattern for k in QUESTION}, "loose": {k: LOOSE[k].pattern for k in QUESTION},
           "fwe_max_frac": FWE_MAX_FRAC, "results": results, "verdict": verdict(results),
           "seconds": round(time.time() - t0)}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out["verdict"]), flush=True)


if __name__ == "__main__":
    main()
    # datasets' streaming threads can abort the interpreter at shutdown (PyGILState_Release, exit 134) after the result
    # is written; leave without finalisation so the exit code reflects the scan.
    import os
    import sys
    sys.stdout.flush()
    os._exit(0)
