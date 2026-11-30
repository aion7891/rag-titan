"""
Comparing two pipelines on the same questions.

    result = paired_bootstrap(scores_a, scores_b)     # how much better is B, and is it real?
    result = mcnemar(a_passed, b_passed)              # pass or fail on every question

Both pipelines answered the same questions, so the comparison looks at each question
on its own: the questions where they differ carry all the information. This is more
sensitive than checking whether two separate error ranges overlap. Example: 384
questions, A right on 300 and B on 280, 44 questions where they disagree (A only on
32, B only on 12): the error ranges overlap, yet mcnemar() says the gap is real.
"""

from math import comb, erfc, sqrt

from rag_titan.evaluation.analysis.intervals import (
    check_confidence,
    check_numbers,
    percentile_range,
    resampled_means,
)

# up to this many disagreeing questions the exact test is used. The plain chi-square
# test says "real difference" too easily for small counts (17 against 7 gives 0.041 by
# chi-square but 0.064 exactly); above this size the two agree and the exact sum is slow
EXACT_UP_TO = 1000
ALPHA = 0.05


def paired_bootstrap(a, b, confidence=0.95, resamples=1000, seed=0):
    """
    Compare the per-question scores of two pipelines.

    Args:
        a: one number per question for the first pipeline.
        b: the same questions, in the same order, for the second pipeline.
        confidence: how sure the range should be (see bootstrap_interval()).
        resamples: how many times to draw again (see bootstrap_interval()).
        seed: the random seed, for a repeatable range.

    Returns:
        {"difference": mean(b) - mean(a), "interval": [low, high], "verdict": ...}
        where the verdict is "b better", "a better" or "within noise": the
        difference counts only when its whole range is on one side of 0.
    """
    check_confidence(confidence)
    first, second = check_numbers(a, "a"), check_numbers(b, "b")
    if len(first) != len(second):
        raise ValueError(f"a and b must cover the same questions: {len(first)} vs {len(second)}")

    gaps = second - first
    low, high = percentile_range(resampled_means(gaps, resamples, seed), confidence)
    verdict = "b better" if low > 0 else "a better" if high < 0 else "within noise"
    return {"difference": float(gaps.mean()), "interval": [low, high], "verdict": verdict}


def mcnemar(a, b):
    """
    Test whether two pipelines pass different questions more than chance explains.

    Args:
        a: True or False for every question: did the first pipeline get it right.
        b: the same for the second pipeline, in the same question order.

    Returns:
        A dict with "only_a" (questions only A got right), "only_b", "statistic",
        "p_value", "significant" (p_value below 0.05) and "method" ("exact" or "chi-square").
        The statistic is (only_a - only_b)^2 / (only_a + only_b). The p-value is the
        exact two-sided binomial one, unless there are more than 1000 disagreements.
    """
    first, second = _passes(a, "a"), _passes(b, "b")
    if len(first) != len(second):
        raise ValueError(f"a and b must cover the same questions: {len(first)} vs {len(second)}")

    only_a = sum(x and not y for x, y in zip(first, second))
    only_b = sum(y and not x for x, y in zip(first, second))
    total = only_a + only_b
    statistic = (only_a - only_b) ** 2 / total if total else 0.0
    exact = total <= EXACT_UP_TO
    p_value = _exact_p(only_a, only_b) if exact else erfc(sqrt(statistic / 2))
    return {"only_a": only_a, "only_b": only_b, "statistic": statistic,
            "p_value": p_value, "significant": p_value < ALPHA,
            "method": "exact" if exact else "chi-square"}


def _exact_p(only_a, only_b):
    """Two-sided exact p-value: the chance of a split this lopsided if A and B were equal."""
    total = only_a + only_b
    if total == 0:
        return 1.0
    smaller = min(only_a, only_b)
    tail = sum(comb(total, i) for i in range(smaller + 1)) / 2 ** total
    return min(1.0, 2 * tail)


def _passes(values, name):
    """Return the pass or fail list as booleans, or raise a ValueError naming the problem."""
    if isinstance(values, (str, bytes, dict)) or not hasattr(values, "__len__"):
        raise ValueError(f"{name} must be a list of True or False")
    if len(values) == 0:
        raise ValueError(f"{name} is empty: there is nothing to compare")
    if not all(item is True or item is False or item in (0, 1) for item in values):
        raise ValueError(f"{name} must hold only True or False (or 1 and 0)")
    return [bool(item) for item in values]
