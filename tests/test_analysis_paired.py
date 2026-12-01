"""Tests for comparing two pipelines: paired bootstrap and McNemar."""

import math

import numpy as np
import pytest

from rag_titan.evaluation.analysis import (
    bootstrap_interval,
    mcnemar,
    paired_bootstrap,
    wilson_interval,
)

# ---- paired bootstrap ----

def test_paired_bootstrap_sees_a_consistent_small_gain_that_separate_ranges_miss():
    rng = np.random.default_rng(5)
    a = rng.uniform(0.3, 0.9, 300)
    b = a + 0.02 + rng.normal(0, 0.01, 300)

    separate_a, separate_b = bootstrap_interval(a), bootstrap_interval(b)
    assert separate_b[0] < separate_a[1]            # the two separate ranges overlap
    result = paired_bootstrap(a, b)
    assert result["verdict"] == "b better"
    assert result["difference"] == pytest.approx(0.02, abs=0.003)
    assert result["interval"][0] > 0


def test_paired_bootstrap_says_a_better_when_b_is_worse():
    a = [0.9, 0.8, 0.7, 0.9, 0.8] * 20
    b = [x - 0.1 for x in a]
    result = paired_bootstrap(a, b)
    assert result["verdict"] == "a better"
    assert result["difference"] == pytest.approx(-0.1)


def test_paired_bootstrap_says_within_noise_for_a_coin_flip_difference():
    rng = np.random.default_rng(6)
    a = (rng.random(100) < 0.5).astype(float)
    b = (rng.random(100) < 0.5).astype(float)
    assert paired_bootstrap(a, b)["verdict"] == "within noise"


def test_paired_bootstrap_of_identical_scores_is_within_noise_with_no_difference():
    result = paired_bootstrap([0.5, 0.7, 0.9], [0.5, 0.7, 0.9])
    assert result["difference"] == 0 and result["interval"] == [0.0, 0.0]
    assert result["verdict"] == "within noise"


def test_paired_bootstrap_is_repeatable_and_checks_lengths():
    a, b = [0.1, 0.5, 0.9, 0.3], [0.2, 0.4, 1.0, 0.5]
    assert paired_bootstrap(a, b, seed=1) == paired_bootstrap(a, b, seed=1)
    with pytest.raises(ValueError, match="same questions: 4 vs 3"):
        paired_bootstrap(a, b[:3])
    with pytest.raises(ValueError, match="empty"):
        paired_bootstrap([], [])


# ---- McNemar ----

def test_mcnemar_worked_example_from_the_design():
    # 384 questions, A right on 300, B on 280, A only on 32 and B only on 12
    a = [True] * 32 + [False] * 12 + [True] * 268 + [False] * 72
    b = [False] * 32 + [True] * 12 + [True] * 268 + [False] * 72
    assert sum(a) == 300 and sum(b) == 280

    result = mcnemar(a, b)
    assert (result["only_a"], result["only_b"]) == (32, 12)
    assert result["statistic"] == pytest.approx(400 / 44)       # 9.09
    assert result["p_value"] == pytest.approx(0.003658, abs=0.00001)   # exact; chi-square: 0.0026
    assert result["significant"] is True
    assert result["method"] == "exact"

    # yet the two separate 95% ranges overlap: the paired test is the sharper one
    assert wilson_interval(300, 384)[0] < wilson_interval(280, 384)[1]


@pytest.mark.parametrize("only_a, only_b, p_value", [
    (9, 1, 22 / 1024),
    (8, 2, 112 / 1024),
    (1, 9, 22 / 1024),
    (5, 5, 1.0),
    (0, 0, 1.0),
    (10, 0, 2 / 1024),
])
def test_mcnemar_exact_p_values_for_few_disagreements(only_a, only_b, p_value):
    a = [True] * only_a + [False] * only_b + [True] * 4
    b = [False] * only_a + [True] * only_b + [True] * 4
    result = mcnemar(a, b)
    assert result["method"] == "exact"
    assert result["p_value"] == pytest.approx(p_value)


def test_mcnemar_exact_is_stricter_than_plain_chi_square_for_small_counts():
    a = [True] * 17 + [False] * 7 + [True] * 10
    b = [False] * 17 + [True] * 7 + [True] * 10
    result = mcnemar(a, b)
    plain = math.erfc(math.sqrt(result["statistic"] / 2))
    corrected = math.erfc(math.sqrt((abs(17 - 7) - 1) ** 2 / 24 / 2))
    assert plain < 0.05 < result["p_value"]            # plain says real, exact says not proven
    assert result["p_value"] == pytest.approx(corrected, abs=0.005)
    assert result["significant"] is False


def test_mcnemar_uses_chi_square_only_for_very_many_disagreements():
    a = [True] * 700 + [False] * 600
    b = [False] * 700 + [True] * 600
    result = mcnemar(a, b)
    assert result["method"] == "chi-square"
    assert result["p_value"] == pytest.approx(math.erfc(math.sqrt(10000 / 1300 / 2)))
    exact = mcnemar(a[:1000], b[:1000])            # 700 vs 300: exact path, same direction
    assert exact["method"] == "exact" and exact["significant"]


def test_mcnemar_not_significant_when_pipelines_split_evenly():
    a = [True] * 20 + [False] * 20
    b = [False] * 20 + [True] * 20
    result = mcnemar(a, b)
    assert result["statistic"] == 0 and result["significant"] is False


def test_mcnemar_accepts_ones_and_zeros_and_is_symmetric():
    a, b = [1, 1, 0, 1, 0, 0], [0, 1, 1, 1, 0, 0]
    forward, backward = mcnemar(a, b), mcnemar(b, a)
    assert (forward["only_a"], forward["only_b"]) == (backward["only_b"], backward["only_a"])
    assert forward["p_value"] == backward["p_value"]


@pytest.mark.parametrize("a, b, word", [
    ([True], [True, False], "same questions"), ([], [], "empty"),
    ("TF", [True, False], "list of True or False"),
    ([True, 2], [True, False], "only True or False"),
    ([True, None], [True, False], "only True or False"),
    ([True, "yes"], [True, False], "only True or False"),
])
def test_mcnemar_rejects_bad_input(a, b, word):
    with pytest.raises(ValueError, match=word):
        mcnemar(a, b)
