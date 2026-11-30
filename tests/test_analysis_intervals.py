"""Tests for the error ranges of one score: Wilson and bootstrap."""

import time

import numpy as np
import pytest

from rag_titan.evaluation.analysis import bootstrap_interval, paired_bootstrap, wilson_interval

# ---- Wilson: values checked against published tables (Newcombe 1998 and others) ----

@pytest.mark.parametrize("successes, n, low, high", [
    (5, 10, 0.2366, 0.7634),
    (0, 10, 0.0, 0.2775),
    (10, 10, 0.7225, 1.0),
    (0, 20, 0.0, 0.1611),
    (81, 263, 0.2553, 0.3662),
])
def test_wilson_matches_published_values(successes, n, low, high):
    got_low, got_high = wilson_interval(successes, n)
    assert got_low == pytest.approx(low, abs=0.0001)
    assert got_high == pytest.approx(high, abs=0.0001)


def test_wilson_ends_are_exact_when_nothing_or_everything_passed():
    # rounding once gave 2.8e-17 instead of 0 on Linux, so the range missed the rate 0
    for n in range(1, 60):
        assert wilson_interval(0, n)[0] == 0.0 and wilson_interval(n, n)[1] == 1.0


def test_wilson_is_mirrored_for_successes_and_failures():
    low, high = wilson_interval(3, 40)
    mirror_low, mirror_high = wilson_interval(37, 40)
    assert (mirror_low, mirror_high) == pytest.approx((1 - high, 1 - low))


def test_wilson_stays_inside_zero_and_one():
    for n in (1, 2, 5, 50):
        for successes in range(n + 1):
            low, high = wilson_interval(successes, n)
            assert 0 <= low <= successes / n <= high <= 1


def test_wilson_is_wider_for_more_confidence_and_narrower_for_more_questions():
    assert wilson_interval(50, 100, 0.99)[1] - wilson_interval(50, 100, 0.99)[0] > \
        wilson_interval(50, 100)[1] - wilson_interval(50, 100)[0]
    small = wilson_interval(50, 100)
    big = wilson_interval(500, 1000)
    assert big[1] - big[0] < small[1] - small[0]


def test_wilson_agrees_with_the_textbook_size_rule():
    # design rule: n = 0.96 / e^2, so 384 questions give about +-5 points at p = 0.5
    low, high = wilson_interval(192, 384)
    assert (high - low) / 2 == pytest.approx(0.05, abs=0.001)


@pytest.mark.parametrize("successes, n", [(-1, 10), (11, 10), (1, 0), (1.5, 10), (True, 10),
                                          (1, True), ("1", 10)])
def test_wilson_rejects_bad_counts(successes, n):
    with pytest.raises(ValueError):
        wilson_interval(successes, n)


@pytest.mark.parametrize("confidence", [0, 1, 1.5, -0.2, True, "0.95", None])
def test_every_interval_rejects_a_bad_confidence(confidence):
    with pytest.raises(ValueError, match="confidence"):
        wilson_interval(5, 10, confidence)
    with pytest.raises(ValueError, match="confidence"):
        bootstrap_interval([1, 0], confidence)
    with pytest.raises(ValueError, match="confidence"):
        paired_bootstrap([1, 0], [0, 1], confidence)


# ---- bootstrap ----

def test_bootstrap_is_repeatable_for_a_seed_and_differs_for_another():
    values = [0.2, 0.9, 0.5, 0.7, 0.1, 0.8, 0.4]
    assert bootstrap_interval(values, seed=3) == bootstrap_interval(values, seed=3)
    assert bootstrap_interval(values, seed=3) != bootstrap_interval(values, seed=4)


def test_bootstrap_range_holds_the_average_and_is_sorted():
    values = [0.2, 0.9, 0.5, 0.7, 0.1, 0.8, 0.4]
    low, high = bootstrap_interval(values)
    assert low <= sum(values) / len(values) <= high


def test_bootstrap_of_identical_values_has_no_spread():
    assert bootstrap_interval([0.6] * 30) == pytest.approx([0.6, 0.6])
    assert bootstrap_interval([True] * 10) == pytest.approx([1.0, 1.0])


def test_bootstrap_accepts_true_and_false():
    low, high = bootstrap_interval([True, False] * 50)
    assert 0.35 < low < 0.5 < high < 0.65


def test_bootstrap_agrees_with_wilson_for_pass_rates():
    values = [1] * 280 + [0] * 120
    boot = bootstrap_interval(values, resamples=4000)
    wilson = wilson_interval(280, 400)
    assert boot == pytest.approx(wilson, abs=0.01)


def test_bootstrap_range_shrinks_with_more_questions():
    rng = np.random.default_rng(1)
    small = bootstrap_interval(rng.random(50))
    big = bootstrap_interval(rng.random(2000))
    assert big[1] - big[0] < (small[1] - small[0]) / 3


def test_bootstrap_covers_the_truth_about_as_often_as_promised():
    rng = np.random.default_rng(11)
    hits = 0
    trials = 200
    for trial in range(trials):
        sample = (rng.random(100) < 0.6).astype(float)
        low, high = bootstrap_interval(sample, seed=trial)
        hits += low <= 0.6 <= high
    assert 0.90 <= hits / trials <= 0.99


def test_wilson_covers_the_truth_about_as_often_as_promised():
    rng = np.random.default_rng(12)
    hits = 0
    for _ in range(400):
        low, high = wilson_interval(int((rng.random(100) < 0.6).sum()), 100)
        hits += low <= 0.6 <= high
    assert 0.92 <= hits / 400 <= 0.98


def test_bootstrap_on_many_questions_uses_blocks_and_stays_repeatable():
    values = np.random.default_rng(2).random(3000)
    first = bootstrap_interval(values, resamples=1000)
    assert first == bootstrap_interval(values, resamples=1000)
    assert first[0] < values.mean() < first[1]


def test_bootstrap_of_400_questions_and_15_metrics_is_fast():
    rng = np.random.default_rng(3)
    metrics = [rng.random(400) for _ in range(15)]
    started = time.perf_counter()
    for values in metrics:
        bootstrap_interval(values, resamples=1000)
    assert time.perf_counter() - started < 5


@pytest.mark.parametrize("values, word", [
    ([], "empty"), ("0.5", "list of numbers"), (None, "list of numbers"),
    ({"a": 1}, "list of numbers"), ([0.5, None], "finite"),
    ([0.5, float("nan")], "finite"), ([0.5, float("inf")], "finite"),
    ([[1, 2], [3, 4]], "flat"), (["a", "b"], "only numbers"),
])
def test_bootstrap_rejects_bad_values(values, word):
    with pytest.raises(ValueError, match=word):
        bootstrap_interval(values)


@pytest.mark.parametrize("resamples, seed", [(99, 0), (1000.5, 0), (True, 0), (1000, -1),
                                              (1000, 1.5), (1000, True)])
def test_bootstrap_rejects_bad_resamples_and_seed(resamples, seed):
    with pytest.raises(ValueError):
        bootstrap_interval([0.1, 0.2], resamples=resamples, seed=seed)
