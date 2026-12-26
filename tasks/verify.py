"""Verifier for the synthetic tasks (brief §6.1).

Exact match on the text after the first ``####`` (whitespace stripped, only up
to the end of that line), reward 1.0; producing the field with a wrong answer
earns the 0.1 format reward; no field earns 0.
"""
import re

_FIELD = re.compile(r"####([^\n]*)")


def extract(completion):
    match = _FIELD.search(completion)
    return None if match is None else " ".join(match.group(1).split())


def reward(completion, answer):
    got = extract(completion)
    if got is None:
        return 0.0
    return 1.0 if got == " ".join(answer.split()) else 0.1


def correct(completion, answer):
    return reward(completion, answer) == 1.0
