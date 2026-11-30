"""Tests for the error range of the scorecard (bootstrap over questions)."""

import time

import numpy as np
import pytest
from fault_pipeline import run_pipeline

from rag_titan.evaluation import RAGEvaluator
from rag_titan.evaluation.analysis.score_interval import (
    _draws,
    _links,
    _redrawn,
    _tables,
    scorecard_intervals,
)
from rag_titan.evaluation.scoring.scorecard import ScoreAggregator


@pytest.fixture(scope="module")
def healthy():
    data = run_pipeline("healthy")
    return RAGEvaluator(k=5).evaluate(**data)


def test_drawing_every_question_once_gives_back_the_reported_scorecard(healthy):
    """The averaged metrics are rebuilt from the per-question rows: they must match."""
    ids = sorted({row["query_id"] for row in healthy["retrieval"]["per_query"]})
    tables = _tables(healthy, ids)
    links = _links(healthy, tables)
    once = np.ones((1, len(ids)), dtype=int)

    means = next(iter(_draws(tables, once)))
    rebuilt = ScoreAggregator().evaluate(_redrawn(healthy, links, means))

    assert rebuilt["overall"]["score"] == healthy["scorecard"]["overall"]["score"]
    for stage, card in healthy["scorecard"]["stages"].items():
        assert rebuilt["stages"][stage]["score"] == card["score"], stage


def test_every_averaged_metric_is_linked_and_the_others_are_left_alone(healthy):
    ids = sorted({row["query_id"] for row in healthy["retrieval"]["per_query"]})
    links = {(stage, key) for stage, key, *_ in _links(healthy, _tables(healthy, ids))}
    assert ("retrieval", "recall_at_k") in links
    assert ("reranking", "ndcg_at_k") in links              # summary name differs from the column
    assert ("end_to_end", "answer_f1") in links             # kept per question by generation
    assert ("retrieval", "p95_latency_ms") not in links     # a percentile is not an average
    assert ("retrieval", "query_count") not in links


def test_the_range_holds_the_reported_score_and_is_repeatable(healthy):
    ranges, note = scorecard_intervals(healthy)
    low, high = ranges["scorecard.overall"]
    assert note is None
    assert low <= healthy["scorecard"]["overall"]["score"] <= high
    assert (scorecard_intervals(healthy)[0] == ranges
            and scorecard_intervals(healthy, seed=1)[0] != ranges)


def test_every_stage_gets_a_range_that_holds_its_score(healthy):
    ranges, _ = scorecard_intervals(healthy)
    for stage, card in healthy["scorecard"]["stages"].items():
        low, high = ranges[f"scorecard.stages.{stage}"]
        assert low - 1e-9 <= card["score"] <= high + 1e-9, stage


def test_stages_that_are_not_per_question_have_no_spread(healthy):
    ranges, _ = scorecard_intervals(healthy)
    assert ranges["scorecard.stages.chunking"][0] == ranges["scorecard.stages.chunking"][1]


def test_more_questions_give_a_narrower_range():
    def width(count):
        data = run_pipeline("reverse_rerank")
        data["queries"] = [dict(q, id=f"{q['id']}-{n}") for n in range(count)
                           for q in data["queries"]]
        report = RAGEvaluator(k=5).evaluate(**data)
        low, high = scorecard_intervals(report)[0]["scorecard.stages.retrieval"]
        return high - low
    assert width(1) > 0 and width(4) < width(1)


def test_a_report_scored_with_other_weights_is_skipped_with_a_note(healthy):
    custom = RAGEvaluator(k=5, scorer=ScoreAggregator(stage_weights={"retrieval": 90}))
    data = run_pipeline("healthy")
    report = custom.evaluate(**data)
    ranges, note = scorecard_intervals(report)
    assert ranges == {} and "other settings" in note

    ranges, note = scorecard_intervals(report, scorer=custom.scorer)
    assert note is None and "scorecard.overall" in ranges


def test_too_few_questions_gives_a_note_not_a_crash():
    report = RAGEvaluator(k=3).evaluate(queries=[{"id": "q", "expected_chunk_ids": ["c1"],
                                                  "retrieved_ids": ["c1"]}])
    assert scorecard_intervals(report) == ({}, "too few questions for a score range")


def test_a_report_without_per_question_rows_gives_a_note():
    ranges, note = scorecard_intervals({"scorecard": {}})
    assert ranges == {} and note


def test_it_is_fast_for_400_questions(healthy):
    data = run_pipeline("healthy")
    data["queries"] = [dict(q, id=f"{q['id']}-{n}") for n in range(12) for q in data["queries"]]
    report = RAGEvaluator(k=5).evaluate(**data)
    started = time.perf_counter()
    scorecard_intervals(report)
    assert len(data["queries"]) >= 400 and time.perf_counter() - started < 5


@pytest.mark.parametrize("kwargs", [{"confidence": 1.2}, {"resamples": 50}, {"seed": -1}])
def test_bad_settings_raise(healthy, kwargs):
    with pytest.raises(ValueError):
        scorecard_intervals(healthy, **kwargs)


def test_a_metric_that_is_not_the_average_of_its_column_is_not_redrawn():
    report = {"generation": {"summary": {"answer_f1": 0.9, "exact_match": 0.5},
                             "per_query": [{"query_id": "a", "answer_f1": 0.5, "exact_match": 1},
                                           {"query_id": "b", "answer_f1": 0.7, "exact_match": 0}]}}
    tables = _tables(report, ["a", "b"])
    linked = {(stage, key) for stage, key, *_ in _links(report, tables)}
    assert linked == {("generation", "exact_match")}       # 0.9 is not the mean 0.6 of the column
