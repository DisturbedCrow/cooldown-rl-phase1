"""Verifier for the synthetic tasks (brief §6.1, hardened per the Stage 0b prompt §4.3).

The answer field is the text after the **last** marker (``####`` for Track N, ``Final answer:`` for
Track S; ``tasks.gen.MARKERS``, read from the task config) in the completion, up to
the end of that line, with whitespace normalised. FineMath (Track S data) uses
``####`` as a markdown heading ("#### Explanation:"), so reading the last field
lets a model that writes a heading and then the answer still be scored on the
answer.

Rewards: 1.0 when the field equals the reference answer; 0.1 (format reward)
when the field is well formed — an integer or a whitespace-separated list of
integers — but wrong; 0.0 when there is no field or it is not well formed.
"""
import re

_INTS = re.compile(r"-?\d+(?: -?\d+)*")
_FIELDS = {}


def _field(marker):
    if marker not in _FIELDS:
        _FIELDS[marker] = re.compile(re.escape(marker) + r"([^\n]*)")
    return _FIELDS[marker]


def extract(completion, marker="####"):
    """Normalised text of the last marker field, or None when there is none."""
    fields = _field(marker).findall(completion)
    return None if not fields else " ".join(fields[-1].split())


def well_formed(field):
    return field is not None and _INTS.fullmatch(field) is not None


def reward(completion, answer, marker="####"):
    got = extract(completion, marker)
    if not well_formed(got):
        return 0.0
    return 1.0 if got == " ".join(answer.split()) else 0.1


def correct(completion, answer, marker="####"):
    return reward(completion, answer, marker) == 1.0
