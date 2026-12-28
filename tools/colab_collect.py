"""Decode the ``@@RESULT <name> <base64 gzip json>`` lines printed by tools/colab_prerl.py into results/.

    python tools/colab_collect.py <saved notebook text> [--account NAME]

passk   -> results/stage3/passk-colab/n-s<k>-<arm>/calibration.json (+ run.json: command, seconds, log tail)
measure -> results/stage3/measure-colab/n-s<k>-<arm>/measure.json   (+ run.json)
Existing files are never overwritten (results/ only grows); a repeated result is reported and skipped.
"""
import argparse
import base64
import gzip
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
LINE = re.compile(r"@@RESULT (\S+) ([A-Za-z0-9+/=]{100,})")  # a payload, not the notebook's own "@@RESULT rl-..." text


def collect(text, results=ROOT / "results", account=None):
    written, skipped = [], []
    for name, blob in LINE.findall(text):
        try:
            payload = json.loads(gzip.decompress(base64.b64decode(blob)))
        except Exception:  # a cut or wrapped line: not a result
            continue
        kind, rest = name.split("-", 1)
        if kind == "rl":  # tools/colab_rl.py: the run's small files, as the Kaggle lanes write them
            folder = results / "stage4" / "colab" / rest
            sft = rest.startswith("p15-")  # a Phase 1.5 SFT job (cmd-job layout: <name>/run/* + DONE)
            if rest.startswith("rl-p15-") or sft:  # Phase 1.5 job: results/phase15/<wave>/<name>/
                folder = results / "phase15" / rest.split("-")[1 if sft else 2] / rest
                try:
                    finished = json.loads(payload.get("segment.json") or "{}").get("finished")
                except json.JSONDecodeError:
                    finished = False
                if not finished:  # a failed run is kept apart, so it never blocks its job's real result
                    import hashlib
                    folder = results / "phase15" / "_failed" / f"{rest}-{hashlib.sha256(blob.encode()).hexdigest()[:8]}"
            if (folder / "run.json").exists():
                skipped.append(name)
                continue
            folder.mkdir(parents=True, exist_ok=True)
            target = folder / "run" if rest.startswith("p15-") and "_failed" not in str(folder) else folder
            target.mkdir(parents=True, exist_ok=True)
            for f in ("config.json", "segment.json", "eval.jsonl", "steps.jsonl", "rollouts.jsonl", "loss.json"):
                if f in payload:
                    (target / f).write_text(payload.pop(f))
            if target != folder:
                (folder / "DONE").write_text("0\n")  # the queue's done marker for a cmd job (tools/p15_dispatch.py)
            payload["colab_account"] = account
            (folder / "run.json").write_text(json.dumps(payload, indent=1) + "\n")
            written.append(name)
            continue
        sub = {"passk": "passk-colab", "measure": "measure-colab"}.get(kind) or f"{kind}-colab"  # e.g. passkx1-colab
        folder = results / "stage3" / sub / rest
        main_name, main_key = ("calibration.json", "calibration") if kind.startswith("passk") else ("measure.json", "measure")
        if (folder / "run.json").exists():
            skipped.append(name)
            continue
        folder.mkdir(parents=True, exist_ok=True)
        if main_key in payload:
            (folder / main_name).write_text(json.dumps(payload.pop(main_key), indent=1) + "\n")
        payload["colab_account"] = account
        (folder / "run.json").write_text(json.dumps(payload, indent=1) + "\n")
        written.append(name)
    return written, skipped


def main():
    p = argparse.ArgumentParser()
    p.add_argument("text")
    p.add_argument("--account")
    args = p.parse_args()
    written, skipped = collect(Path(args.text).read_text(), account=args.account)
    print(json.dumps({"written": written, "skipped": skipped}, indent=1))


if __name__ == "__main__":
    main()
