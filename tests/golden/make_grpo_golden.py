"""Writes tests/golden/grpo_stub_*.jsonl: the CPU stub GRPO case run by the code at 73dbbc4 (Phase 1's last commit).

tests/test_phase15.py::Phase1RegressionTest re-runs the same case with the current code and requires every
non-timing field of every row to be equal. Run only to (re)create the golden files from a Phase 1 checkout.
"""
import json
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tests.test_rl import StubCharTokenizer, StubGenerator, small_cfg, tiny_init  # noqa: E402
from rl import grpo  # noqa: E402

HERE = Path(__file__).resolve().parent


def run_case(out_dir):
    tok = StubCharTokenizer()
    root = Path(out_dir)
    cfg = small_cfg(tiny_init(root / "init"), steps=3, eval_every=2)
    grpo.train(cfg, root / "run", device="cpu", generator=StubGenerator(tok), tokenizer=tok)
    return root / "run"


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        run = run_case(tmp)
        for name in ("steps.jsonl", "eval.jsonl"):
            (HERE / f"grpo_stub_{name}").write_text((run / name).read_text())
        import torch
        (HERE / "grpo_stub_meta.json").write_text(json.dumps({"code": "73dbbc4", "torch": torch.__version__}) + "\n")
    print("written")
