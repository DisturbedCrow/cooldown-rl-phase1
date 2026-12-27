"""Metrics shared by the GRPO loop, its evals and the calibration (brief §6.1, §6.2)."""
from collections import Counter
import math

KS = (1, 2, 4, 8, 16, 32, 64)


def pass_at_k(n, c, k):
    """Unbiased pass@k from n samples with c correct (Chen et al. 2021): 1 - C(n-c, k) / C(n, k)."""
    if not (0 <= c <= n and 1 <= k <= n):
        raise ValueError(f"pass@k needs 0 <= c <= n and 1 <= k <= n, got n={n} c={c} k={k}")
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def has_repeated_ngram(ids, n=4, times=3):
    """True when some n-gram of token ids occurs at least ``times`` times (occurrences may overlap)."""
    counts = Counter(tuple(ids[i:i + n]) for i in range(len(ids) - n + 1))
    return any(v >= times for v in counts.values())


def hit_max_length(ids, max_new_tokens, eos_id):
    return len(ids) >= max_new_tokens and (not ids or ids[-1] != eos_id)


def completion_stats(completions, max_new_tokens, eos_id):
    """Mean length (tokens, EOS included), fraction truncated at max length, repetition rate.

    Repetition rate is brief §6.2's: the fraction of completions in which some
    token 4-gram is repeated at least 3 times. The scratchpad format repeats
    short patterns legitimately ("... carry 0; ... carry 0"), so the level is
    not zero for correct answers; compare arms and before/after RL, not with 0.
    """
    if not completions:
        return {"response_len": None, "max_len_frac": None, "repetition_rate": None}
    k = len(completions)
    return {"response_len": sum(len(c) for c in completions) / k,
            "max_len_frac": sum(hit_max_length(c, max_new_tokens, eos_id) for c in completions) / k,
            "repetition_rate": sum(has_repeated_ngram(c) for c in completions) / k}


def mixed_group_frac(rewards):
    """Fraction of prompts whose group rewards are not all equal: the prompts with a non-zero advantage under the
    group-mean baseline (EXTENSIONS_PREREG.md addition 3). Equals 1 - zero_adv_group_frac of rl/grpo.py."""
    if not rewards:
        return None
    return sum(len(set(row)) > 1 for row in rewards) / len(rewards)


def correct_mixed_group_frac(rewards, correct=1.0):
    """Fraction of prompts whose samples are neither all correct nor all incorrect (correctness only, so the 0.1
    format reward does not count as a difference)."""
    if not rewards:
        return None
    return sum(len({r == correct for r in row}) > 1 for row in rewards) / len(rewards)


def text_after_marker(text, marker="####"):
    """The completion text after the last answer marker ('' when there is none)."""
    i = text.rfind(marker)
    return "" if i < 0 else text[i + len(marker):]


def repetition_after_marker(texts, encode, marker="####", n=4, times=3):
    """Q2b: fraction of completions in which some token n-gram repeats >= ``times`` times in the text after the last
    marker. ``encode(text) -> ids`` tokenizes that tail; completions without a marker count as not repeated."""
    if not texts:
        return None
    return sum(has_repeated_ngram(encode(text_after_marker(t, marker)), n, times) for t in texts) / len(texts)
