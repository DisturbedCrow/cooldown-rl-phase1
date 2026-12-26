import itertools
import json
from pathlib import Path
import random
import tempfile
import unittest

import numpy as np

from data import build
from tasks import gen, verify


class TaskTest(unittest.TestCase):
    def test_every_answer_is_right(self):
        rng = random.Random(0)
        for kind in gen.KINDS:
            for size in gen.PRETRAIN_SIZES[kind]:
                for _ in range(30):
                    question, steps, answer = gen.make(kind, rng, size)
                    words = question.split()
                    if kind in ("add", "sub", "mul"):
                        a, op, b = int(words[0]), words[1], int(words[2])
                        expect = {"+": a + b, "-": a - b, "*": a * b}[op]
                        self.assertEqual(answer, str(expect), question)
                        self.assertGreaterEqual(expect, 0)
                    elif kind == "sort":
                        self.assertEqual(answer, " ".join(map(str, sorted(map(int, words[1:])))))
                    elif kind in ("max", "min"):
                        pick = max if kind == "max" else min
                        self.assertEqual(answer, str(pick(map(int, words[1:]))))
                    else:
                        target, values = words[1], words[3:]
                        self.assertEqual(answer, str(values.count(target)))
                    text = gen.format_example(question, steps, answer)
                    self.assertTrue(text.startswith(gen.prompt_of(question)))
                    self.assertEqual(verify.reward(text, answer), 1.0)

    def test_streams_are_deterministic_and_split_disjoint(self):
        first = [e["text"] for e in itertools.islice(gen.stream(3, "train"), 200)]
        again = [e["text"] for e in itertools.islice(gen.stream(3, "train"), 200)]
        self.assertEqual(first, again)
        seen = {}
        for split in ("train", "val", "test"):
            for example in itertools.islice(gen.stream(1, split), 2000):
                self.assertEqual(gen.split_of(example["question"]), split)
                seen.setdefault(example["question"], set()).add(split)
        self.assertTrue(all(len(s) == 1 for s in seen.values()))

    def test_verifier(self):
        self.assertEqual(verify.reward("A: blah\n#### 42", "42"), 1.0)
        self.assertEqual(verify.reward("#### 1 2  3 \nmore", "1 2 3"), 1.0)
        self.assertEqual(verify.reward("#### 41", "42"), 0.1)
        self.assertEqual(verify.reward("42", "42"), 0.0)
        # The last #### field is the answer, not the first.
        self.assertEqual(verify.extract("#### 7\n#### 8"), "8")
        self.assertEqual(verify.reward("#### Explanation:\nwe add the digits #### 42", "42"), 1.0)
        # A heading alone is not a well-formed answer: no format reward.
        self.assertEqual(verify.reward("#### Explanation:", "42"), 0.0)
        self.assertEqual(verify.reward("#### Explanation:\nsome text", "42"), 0.0)
        # Trailing junk on the answer line: wrong, and no format reward because it does not parse.
        self.assertEqual(verify.reward("#### 42 apples", "42"), 0.0)
        self.assertEqual(verify.reward("#### 42.", "42"), 0.0)
        # A wrong but well-formed list still earns the format reward.
        self.assertEqual(verify.reward("#### 3 2 1", "1 2 3"), 0.1)
        self.assertEqual(verify.reward("#### -5", "5"), 0.1)


class FakeTokenizer:
    vocab_size, eos_token_id = 300, 0

    def __call__(self, texts, add_special_tokens=False):
        return {"input_ids": [[1 + (ord(c) % 250) for c in t] for t in texts]}


class BuildTest(unittest.TestCase):
    def test_small_build_is_deterministic_and_disjoint(self):
        docs = [f"document {i} " + "word " * (i % 37 + 5) for i in range(20000)]
        old = build.hub_docs
        build.hub_docs = lambda source: iter(docs)
        try:
            with tempfile.TemporaryDirectory() as tmp:
                one = build.build("N", Path(tmp) / "a", scale=1e-4, log=lambda m: None, tokenizer=FakeTokenizer())
                two = build.build("N", Path(tmp) / "b", scale=1e-4, log=lambda m: None, tokenizer=FakeTokenizer())
                self.assertEqual([f["sha256"] for f in one["files"]], [f["sha256"] for f in two["files"]])
                c = one["counts"]
                self.assertEqual(c["train/fineweb_edu"]["written"], int(1.2e9 * 0.925 * 1e-4))
                self.assertEqual(c["train/tasks"]["written"], int(1.2e9 * 0.075 * 1e-4))
                self.assertEqual(c["val_fwe/fineweb_edu"]["written"], int(5e6 * 1e-4))
                self.assertEqual(one["leak_check"]["train_questions_not_in_train_split"], 0)
                root = Path(tmp) / "a/N"
                total = sum(np.fromfile(p, dtype=np.uint16).size for p in (root / "train").glob("*.bin"))
                self.assertEqual(total, c["train/fineweb_edu"]["written"] + c["train/tasks"]["written"])
                self.assertTrue((root / "val_mix").is_dir() and (root / "samples.jsonl").stat().st_size)
                manifest = json.loads((root / "manifest.json").read_text())
                self.assertEqual(manifest["sources"]["fineweb_edu"]["revision"], build.SOURCES["fineweb_edu"][2])
        finally:
            build.hub_docs = old


if __name__ == "__main__":
    unittest.main()
