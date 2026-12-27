"""Synthetic verifiable tasks with a fixed scratchpad format (brief §4.2, §6.1).

Every example is ``Q: <question>\\nA: <scratchpad>\\n<marker> <answer>``. The RL
prompt is everything up to and including ``A:``; the verifier compares the text
after the marker (see ``tasks.verify``). The marker is per track (``MARKERS``):
Track N keeps ``####``; Track S uses ``Final answer:`` because FineMath, part of
Track S's pretraining mix, writes ``####`` as a markdown heading in 16% of its
documents (human decision D4, 2026-12-27; ``analysis/STAGE1.md``).

Splits are decided by a hash of the question text alone, so a question is in
exactly one of train / val / test no matter which seed, difficulty or stage
generated it. Pretraining and RL-training data use ``train``; held-out val loss
uses ``val``; RL and SFT evaluation use ``test``.
"""
import hashlib
import random

KINDS = ("add", "sub", "mul", "sort", "max", "min", "count")
MARKERS = {"N": "####", "S": "Final answer:"}
DEFAULT_MARKER = MARKERS["N"]
SPLIT_BUCKETS = {"test": range(0, 5), "val": range(5, 7), "train": range(7, 100)}


def split_of(question):
    bucket = int.from_bytes(hashlib.sha256(question.encode()).digest()[:8], "big") % 100
    for name, buckets in SPLIT_BUCKETS.items():
        if bucket in buckets:
            return name
    raise AssertionError(bucket)


def _number(rng, digits):
    return rng.randint(10 ** (digits - 1) if digits > 1 else 0, 10 ** digits - 1)


def add(rng, digits):
    a, b = _number(rng, digits), _number(rng, digits)
    xs, ys = str(a)[::-1], str(b)[::-1]
    steps, carry = [], 0
    for i in range(max(len(xs), len(ys))):
        x = int(xs[i]) if i < len(xs) else 0
        y = int(ys[i]) if i < len(ys) else 0
        total = x + y + carry
        steps.append(f"{x}+{y}+{carry}={total} write {total % 10} carry {total // 10}")
        carry = total // 10
    if carry:
        steps.append(f"write {carry}")
    return f"{a} + {b}", steps, str(a + b)


def sub(rng, digits):
    a, b = sorted((_number(rng, digits), _number(rng, digits)), reverse=True)
    xs, ys = str(a)[::-1], str(b)[::-1]
    steps, borrow = [], 0
    for i in range(len(xs)):
        x = int(xs[i]) - borrow
        y = int(ys[i]) if i < len(ys) else 0
        borrow = 1 if x < y else 0
        steps.append(f"{x + 10 * borrow}-{y}={x + 10 * borrow - y} borrow {borrow}")
    return f"{a} - {b}", steps, str(a - b)


def mul(rng, digits):
    a, b = _number(rng, digits), _number(rng, max(1, (digits + 1) // 2))
    steps, partials = [], []
    for place, d in enumerate(str(b)[::-1]):
        part = a * int(d) * 10 ** place
        partials.append(part)
        steps.append(f"{a}*{int(d) * 10 ** place}={part}")
    running = 0
    for part in partials:
        steps.append(f"{running}+{part}={running + part}")
        running += part
    return f"{a} * {b}", steps, str(a * b)


def _values(rng, length):
    return [rng.randint(0, 99) for _ in range(length)]


def sort_list(rng, length):
    values = _values(rng, length)
    rest, done, steps = list(values), [], []
    while rest:
        smallest = min(rest)
        rest.remove(smallest)
        done.append(smallest)
        steps.append(f"take {smallest} -> {' '.join(map(str, done))}")
    return f"sort {' '.join(map(str, values))}", steps, " ".join(map(str, done))


def _running(rng, length, pick, name):
    values = _values(rng, length)
    best, steps = values[0], [f"start {values[0]}"]
    for v in values[1:]:
        best = pick(best, v)
        steps.append(f"{v} -> {best}")
    return f"{name} {' '.join(map(str, values))}", steps, str(best)


def count(rng, length):
    values = [rng.randint(0, 9) for _ in range(length)]
    target = rng.choice(values) if rng.random() < 0.8 else rng.randint(0, 9)
    seen, steps = 0, []
    for v in values:
        seen += v == target
        steps.append(f"{v} {'yes' if v == target else 'no'} {seen}")
    return f"count {target} in {' '.join(map(str, values))}", steps, str(seen)


def make(kind, rng, size):
    """One (question, scratchpad steps, answer) for ``size`` digits or list length."""
    if kind == "add":
        return add(rng, size)
    if kind == "sub":
        return sub(rng, size)
    if kind == "mul":
        return mul(rng, size)
    if kind == "sort":
        return sort_list(rng, size)
    if kind == "max":
        return _running(rng, size, max, "max")
    if kind == "min":
        return _running(rng, size, min, "min")
    if kind == "count":
        return count(rng, size)
    raise ValueError(kind)


def format_example(question, steps, answer, marker=DEFAULT_MARKER):
    return f"Q: {question}\nA: {'; '.join(steps)}\n{marker} {answer}"


def prompt_of(question):
    return f"Q: {question}\nA:"


# Pretraining mix: a spread of difficulties wide enough that the RL calibration
# (§6.1) can pick a level inside it. Sizes are digits (add/sub/mul) or list
# lengths (sort/max/min/count).
PRETRAIN_SIZES = {"add": range(1, 9), "sub": range(1, 9), "mul": range(1, 6),
                  "sort": range(2, 11), "max": range(2, 13), "min": range(2, 13),
                  "count": range(3, 16)}


def stream(seed, split, kinds=KINDS, sizes=None, max_tries=1000, marker=DEFAULT_MARKER):
    """Infinite deterministic stream of example dicts from one split."""
    sizes = sizes or PRETRAIN_SIZES
    rng = random.Random(f"tasks-{seed}-{split}")
    while True:
        kind = rng.choice(kinds)
        size = rng.choice(list(sizes[kind]))
        for _ in range(max_tries):
            question, steps, answer = make(kind, rng, size)
            if split_of(question) == split:
                break
        else:
            continue
        yield {"kind": kind, "size": size, "question": question, "answer": answer,
               "prompt": prompt_of(question), "text": format_example(question, steps, answer, marker)}
