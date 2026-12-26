"""How often candidate answer markers start a line in the pretraining text (Stage 0b prompt §4.3).

`####` is our answer marker, but FineMath uses it as a markdown heading. This
counts line-initial occurrences of `####` and of candidate replacement markers
in the committed Stage 1 samples, and optionally (``--hub``, CPU, network) in the
first N documents of FineWeb-Edu and FineMath-4+ at the pinned revisions, and
reports documents containing each marker per 10,000 documents.

    python -m tasks.marker_scan                      # committed samples only
    python -m tasks.marker_scan --hub --docs 20000   # plus the Hub streams
"""
import argparse
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
MARKERS = {"####": r"####", "Answer:": r"Answer:", ">>>>": r">>>>", "=>": r"=>", "Final answer:": r"Final answer:"}
PATTERNS = {name: re.compile(r"(?m)^[ \t]*" + rx) for name, rx in MARKERS.items()}
HUB_SOURCES = ("fineweb_edu", "finemath_4plus")


def count(texts):
    texts = list(texts)
    docs = {m: 0 for m in MARKERS}
    lines = {m: 0 for m in MARKERS}
    for text in texts:
        for m, pat in PATTERNS.items():
            hits = len(pat.findall(text))
            lines[m] += hits
            docs[m] += hits > 0
    n = len(texts)
    return {"documents": n,
            "docs_with_marker": docs, "line_starts": lines,
            "docs_per_10k": {m: round(1e4 * docs[m] / n, 1) if n else None for m in MARKERS}}


def sample_texts(track, source):
    path = ROOT / f"results/stage1/{track}-samples.jsonl"
    return [json.loads(l)["text"] for l in path.read_text().splitlines() if json.loads(l)["source"] == source]


def hub_texts(source, n):
    sys.path.insert(0, str(ROOT))
    from data.build import hub_docs
    for i, text in enumerate(hub_docs(source)):
        if i >= n:
            return
        yield text


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--hub", action="store_true", help="Also stream the first --docs documents of each Hub source")
    p.add_argument("--docs", type=int, default=20000)
    p.add_argument("--out", default=str(ROOT / "results/stage1/marker_scan.json"))
    args = p.parse_args()
    result = {"note": "samples are the committed 20-per-source excerpts (240 characters for web text)", "samples": {}}
    for track, sources in (("N", ("fineweb_edu", "tasks")), ("S", ("smollm_fwe_dedup", "cosmopedia_v2", "finemath_4plus", "tasks"))):
        for source in sources:
            result["samples"][f"{track}/{source}"] = count(sample_texts(track, source))
    if args.hub:
        result["hub"] = {source: count(hub_texts(source, args.docs)) for source in HUB_SOURCES}
    Path(args.out).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
