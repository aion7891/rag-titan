"""
Error ranges: how far can a score be from the truth, given only this many questions?

    low, high = wilson_interval(successes=68, n=100)         # a pass rate
    low, high = bootstrap_interval(per_question_scores)      # any average

A score from 100 questions is not exact. Two pipelines that differ by 3 points may
be equal. These two functions give the range the true score probably lies in
(95% by default), with numpy and the standard library only.

The same seed always gives the same range, so a report can be repeated.
"""

from statistics import NormalDist

import numpy as np

# the biggest block of random numbers made at once: keeps memory small for big question sets
BLOCK = 2_000_000


def wilson_interval(successes, n, confidence=0.95):
    """
    Return [low, high], the range of a pass rate (successes out of n questions).

    It is the Wilson score interval: unlike the textbook "p plus or minus" formula it
    stays inside 0 and 1 and is still sensible for small n and for rates near 0 or 1.

    Args:
        successes: how many questions passed (0 to n).
        n: how many questions were asked (at least 1).
        confidence: how sure the range should be, between 0 and 1 (default 0.95).
    """
    check_confidence(confidence)
    if not _is_count(n) or n < 1:
        raise ValueError(f"n must be a whole number of at least 1, got {n!r}")
    if not _is_count(successes) or successes > n:
        raise ValueError(f"successes must be a whole number from 0 to n={n}, got {successes!r}")

    z = NormalDist().inv_cdf(0.5 + confidence / 2)
    rate = successes / n
    scale = 1 + z * z / n
    center = (rate + z * z / (2 * n)) / scale
    half = z * (rate * (1 - rate) / n + z * z / (4 * n * n)) ** 0.5 / scale
    # with no pass the low end is exactly 0, with all passing the high end exactly 1;
    # rounding can leave 2.8e-17 instead, so the range would not hold the rate itself
    low = 0.0 if successes == 0 else min(rate, max(0.0, center - half))
    high = 1.0 if successes == n else max(rate, min(1.0, center + half))
    return [low, high]


def bootstrap_interval(values, confidence=0.95, resamples=1000, seed=0):
    """
    Return [low, high], the range of the average of per-question values.

    The questions are drawn again, with replacement, `resamples` times; the range
    holds the middle `confidence` share of the resulting averages. It works for any
    score (recall, answer F1, latency), not only pass or fail.

    Args:
        values: one number per question (True and False count as 1 and 0).
        confidence: how sure the range should be, between 0 and 1 (default 0.95).
        resamples: how many times to draw again (at least 100).
        seed: the random seed, for a repeatable range.
    """
    check_confidence(confidence)
    numbers = check_numbers(values, "values")
    means = resampled_means(numbers, resamples, seed)
    return percentile_range(means, confidence)


def resampled_means(numbers, resamples, seed):
    """Return the average of `resamples` redraws of the numbers, as a numpy array."""
    check_resampling(resamples, seed)
    generator = np.random.default_rng(seed)
    size = len(numbers)
    block = max(1, BLOCK // size)
    parts = []
    left = resamples
    while left > 0:
        take = min(block, left)
        picks = generator.integers(0, size, size=(take, size))
        parts.append(numbers[picks].mean(axis=1))
        left -= take
    return np.concatenate(parts)


def check_resampling(resamples, seed):
    """Raise a ValueError unless resamples is at least 100 and seed a whole number."""
    if not _is_count(resamples) or resamples < 100:
        raise ValueError(f"resamples must be a whole number of at least 100, got {resamples!r}")
    if not _is_count(seed):
        raise ValueError(f"seed must be a whole number of at least 0, got {seed!r}")


def percentile_range(means, confidence):
    """Return [low, high] holding the middle `confidence` share of the numbers."""
    tail = 100 * (1 - confidence) / 2
    low, high = np.percentile(means, [tail, 100 - tail])
    return [float(low), float(high)]


def check_numbers(values, name):
    """Return the values as a float numpy array, or raise a ValueError naming the problem."""
    if isinstance(values, (str, bytes, dict)) or not hasattr(values, "__len__"):
        raise ValueError(f"{name} must be a list of numbers")
    if len(values) == 0:
        raise ValueError(f"{name} is empty: there is nothing to measure")
    try:
        numbers = np.array(values, dtype=float)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must hold only numbers")
    if numbers.ndim != 1 or not np.isfinite(numbers).all():
        raise ValueError(f"{name} must be a flat list of finite numbers (no None or NaN)")
    return numbers


def check_confidence(confidence):
    """Raise a ValueError unless confidence is a number strictly between 0 and 1."""
    ok = isinstance(confidence, (int, float)) and not isinstance(confidence, bool)
    if not ok or not 0 < confidence < 1:
        raise ValueError(f"confidence must be a number between 0 and 1, got {confidence!r}")


def _is_count(value):
    """Return True for a whole number of at least 0 (not a bool)."""
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0
