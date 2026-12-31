"""Problems for RL: training prompts, held-out eval problems, optional few-shot prefixes.

Everything here is a pure function of seeds, so every arm sees the same eval set
and a resumed run continues the same prompt sequence.

- RL prompts come from the ``train`` split (``tasks.gen.split_of``); the prompts
  of step k depend only on (seed, k).
- Eval problems come from the ``test`` split, drawn with ``eval_seed`` (not the
  RL seed), balanced round-robin over the frozen task entries, all distinct.
- Few-shot prefixes (``few_shot`` > 0) are n solved examples of the same
  (kind, size) from the ``train`` split, fixed by ``few_shot_seed``. They can
  never contain an eval problem: the splits are disjoint by hash and the eval
  questions are excluded explicitly as well. An RL prompt is never one of its
  own prefix's questions.

**Few-shot is for the exploratory SmolLM2 run only** (STATUS Q6: "2–3 solved
examples in the prompt"). The Track N arms are run zero-shot; using few-shot
for them would need a pre-registration amendment first. A run with few_shot > 0
is labelled ``exploratory`` in its config and in every monitor figure.

A frozen task config (written by ``rl.calibrate``) looks like::

    {"version": 1, "tasks": [{"kind": "add", "size": 3}, {"kind": "max", "size": 6}], ...}
"""
import json
from pathlib import Path
import random

from tasks import gen

TASK_CONFIG_VERSION = 1


def marker_of(task_cfg):
    """The answer marker of a task config: its ``marker`` field, else Track N's ``####``.

    Read, never written back: a Track N config without the field stays byte-identical, so the run identity of
    every existing Track N run is unchanged."""
    marker = task_cfg.get("marker", gen.DEFAULT_MARKER)
    if marker not in gen.MARKERS.values():
        raise SystemExit(f"Unknown answer marker {marker!r}; known: {sorted(gen.MARKERS.values())}")
    return marker


# Phase 1.6 P2.2: a file-backed GSM8K placeholder kind ("gsm8k", size 1; the config's "bank" names the JSON). Every
# generated kind is untouched; this kind is valid only in a config that names its bank.
BANK_KIND = "gsm8k"
_BANK = {}


def _load_bank(path):
    root = Path(__file__).resolve().parents[1]
    p = Path(path) if Path(path).is_absolute() else root / path
    return json.loads(p.read_text())


def load_task_config(source):
    """The frozen task config from a path or a dict, validated."""
    cfg = dict(source) if isinstance(source, dict) else json.loads(Path(source).read_text())
    tasks = cfg.get("tasks")
    if not tasks:
        raise SystemExit("Task config has no tasks; rl.calibrate selected none (a human must decide)")
    for entry in tasks:
        if entry.get("kind") == BANK_KIND and entry.get("size") == 1 and cfg.get("bank"):
            _BANK.setdefault("data", _load_bank(cfg["bank"]))
            continue
        if entry.get("kind") not in gen.ALL_KINDS or not isinstance(entry.get("size"), int) or entry["size"] < 1:
            raise SystemExit(f"Bad task entry {entry}")
    if len({(e["kind"], e["size"]) for e in tasks}) != len(tasks):
        raise SystemExit("Duplicate task entries")
    marker_of(cfg)
    return cfg


def _rng(*parts):
    return random.Random("-".join(str(p) for p in parts))


def draw(kind, size, split, rng, exclude=(), max_tries=20_000):
    """One problem of (kind, size) from ``split`` whose question is not in ``exclude``; None if none found."""
    if kind == BANK_KIND:
        pool = [x for x in _BANK["data"][split] if x["question"] not in exclude]
        if not pool:
            return None
        x = rng.choice(pool)
        text = (f"{gen.prompt_of(x['question'])} {x['solution']}\n{_BANK['data'].get('marker', 'Final answer:')} "
                f"{x['answer']}")
        return {"kind": kind, "size": size, "question": x["question"], "answer": str(x["answer"]), "text": text}
    for _ in range(max_tries):
        question, steps, answer = gen.make(kind, rng, size)
        if gen.split_of(question) == split and question not in exclude:
            return {"kind": kind, "size": size, "question": question, "answer": answer,
                    "text": gen.format_example(question, steps, answer)}
    return None


def eval_problems(tasks, n=512, seed=0):
    """``n`` distinct test-split problems, round-robin over the task entries.

    An entry that cannot yield another distinct problem (a tiny size has few
    test questions) drops out and the others fill its share.
    """
    rngs = {(e["kind"], e["size"]): _rng("rl-eval", seed, e["kind"], e["size"]) for e in tasks}
    live = [(e["kind"], e["size"]) for e in tasks]
    seen, out, i = set(), [], 0
    while len(out) < n:
        if not live:
            raise SystemExit(f"Only {len(out)} distinct test problems exist for these task entries")
        key = live[i % len(live)]
        problem = draw(*key, "test", rngs[key], exclude=seen)
        if problem is None:
            live.remove(key)
            continue
        seen.add(problem["question"])
        out.append(problem)
        i += 1
    return out


def few_shot_examples(tasks, n, seed, exclude=()):
    """{(kind, size): [n solved train-split examples]}, fixed by seed, none of whose questions is in exclude."""
    shots = {}
    for e in tasks:
        rng, picked = _rng("rl-fewshot", seed, e["kind"], e["size"]), []
        while len(picked) < n:
            problem = draw(e["kind"], e["size"], "train", rng, exclude=set(exclude) | {p["question"] for p in picked})
            if problem is None:
                raise SystemExit(f"Cannot find {n} few-shot examples for {e}")
            picked.append(problem)
        shots[(e["kind"], e["size"])] = picked
    return shots


class Prompter:
    """Prompt text for a problem: the (kind, size) few-shot prefix, if any, then ``Q: <question>\\nA:``."""

    def __init__(self, tasks, few_shot=0, few_shot_seed=0, sep="\n\n", exclude=()):
        self.few_shot, self.sep = few_shot, sep
        self.shots = few_shot_examples(tasks, few_shot, few_shot_seed, exclude) if few_shot else {}

    def prefix(self, kind, size):
        return "".join(p["text"] + self.sep for p in self.shots.get((kind, size), []))

    def prompt(self, problem):
        return self.prefix(problem["kind"], problem["size"]) + gen.prompt_of(problem["question"])

    def shot_questions(self):
        return {p["question"] for picked in self.shots.values() for p in picked}


def rl_batch(tasks, prompts_per_step, seed, step, exclude=()):
    """The RL problems of one step: train split, balanced over entries, a function of (seed, step) only."""
    rng = _rng("rl-train", seed, step)
    keys = [(tasks[i % len(tasks)]["kind"], tasks[i % len(tasks)]["size"]) for i in range(prompts_per_step)]
    rng.shuffle(keys)
    out = []
    for kind, size in keys:
        problem = draw(kind, size, "train", rng, exclude=exclude)
        if problem is None:
            raise SystemExit(f"No train-split problem for {kind} {size}")
        out.append(problem)
    return out
