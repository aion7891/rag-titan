"""Tests for ranking scores that count every way to the answer (gold or an alternative)."""

import math

import pytest

from rag_titan.evaluation import RAGEvaluator
from rag_titan.evaluation.analysis.evidence import trace_evidence
from rag_titan.evaluation.stages.answer_ways import (
    answer_ways,
    graded_relevance,
    query_ranking_scores,
)
from rag_titan.evaluation.stages.queries import relevance_of
from rag_titan.evaluation.stages.ranking import ranking_scores

QUERY = {"id": "q1", "expected_chunk_ids": ["g1", "g2"], "alternative_chunk_ids": [["a1"]],
         "related_chunk_ids": ["r1"]}


def scores(ids, **changes):
    return query_ranking_scores(ids, {**QUERY, **changes}, k=3)


def test_a_query_without_other_chunks_scores_exactly_as_before():
    plain = {"id": "q1", "expected_chunk_ids": ["g1", "g2"]}
    for ids in (["x", "g1"], ["g2", "g1", "x"], ["x", "y"], []):
        assert query_ranking_scores(ids, plain, 3) == ranking_scores(ids, relevance_of(plain), 3)
    assert answer_ways(plain) is None


def test_finding_only_the_alternative_counts_as_found():
    found = scores(["x", "a1", "y"])
    assert (found["recall_at_k"], found["hit_at_k"], found["mrr_at_k"]) == (1.0, 1.0, 0.5)
    assert found["precision_at_k"] == pytest.approx(1 / 3)
    assert found["average_precision_at_k"] == 0.5


def test_the_gold_still_needs_all_its_chunks_for_full_recall():
    assert scores(["g1", "x", "y"])["recall_at_k"] == 0.5
    assert scores(["g1", "g2", "y"])["recall_at_k"] == 1.0
    missed = scores(["x", "r1", "y"])                    # related is not an answer
    assert (missed["recall_at_k"], missed["hit_at_k"], missed["mrr_at_k"]) == (0.0, 0.0, 0.0)


def test_precision_counts_every_useful_chunk():
    assert scores(["g1", "a1", "x"])["precision_at_k"] == pytest.approx(2 / 3)


def test_ndcg_grades_gold_3_alternative_2_related_1():
    assert graded_relevance(QUERY) == {"r1": 1, "a1": 2, "g1": 3, "g2": 3}
    gain = lambda grade, rank: (2 ** grade - 1) / math.log2(rank + 1)  # noqa: E731
    ideal = gain(3, 1) + gain(3, 2) + gain(2, 3)
    assert scores(["a1", "r1", "x"])["ndcg_at_k"] == pytest.approx((gain(2, 1) + gain(1, 2))
                                                                   / ideal)
    assert scores(["g1", "g2", "a1"])["ndcg_at_k"] == pytest.approx(1.0)


def test_a_chunk_both_gold_and_alternative_keeps_grade_3():
    assert graded_relevance({**QUERY, "alternative_chunk_ids": [["g1"]]})["g1"] == 3


def test_related_chunks_alone_change_only_ndcg():
    query = {"id": "q1", "expected_chunk_ids": ["g1"], "related_chunk_ids": ["r1"]}
    plain = ranking_scores(["r1", "g1"], {"g1": 1}, 3)
    graded = query_ranking_scores(["r1", "g1"], query, 3)
    assert {k: v for k, v in graded.items() if k != "ndcg_at_k"} == {
        k: v for k, v in plain.items() if k != "ndcg_at_k"}
    assert graded["ndcg_at_k"] != plain["ndcg_at_k"]


def test_no_chunk_in_any_way_cannot_be_scored():
    found = query_ranking_scores(["x"], {"id": "q1", "expected_chunk_ids": [],
                                         "alternative_chunk_ids": [[]],
                                         "related_chunk_ids": ["r1"]}, 3)
    assert set(found.values()) == {None}


@pytest.mark.parametrize("changes, words", [
    ({"alternative_chunk_ids": ["a1"]}, "list of lists of chunk ids"),
    ({"alternative_chunk_ids": "a1"}, "list of lists of chunk ids"),
    ({"related_chunk_ids": "r1"}, "'related_chunk_ids' must be a list"),
])
def test_wrong_shapes_are_refused(changes, words):
    with pytest.raises(ValueError, match=words):
        answer_ways({**QUERY, **changes})


def test_the_retrieval_and_reranking_stages_count_the_alternative():
    query = {**QUERY, "retrieved_ids": ["x", "y", "a1"], "reranked_ids": ["a1", "x", "y"]}
    report = RAGEvaluator(k=3).evaluate(queries=[query])
    retrieval = report["retrieval"]["per_query"][0]
    reranking = report["reranking"]["per_query"][0]
    assert retrieval["recall_at_k"] == 1.0 and retrieval["mrr_at_k"] == pytest.approx(1 / 3)
    assert reranking["after_mrr"] == 1.0 and reranking["first_relevant_rank_change"] == 2


def test_the_evidence_trace_counts_a_kept_alternative():
    found = {"groups": [{"g1"}, {"g2"}], "alternatives": [{"a1"}], "whole": None}
    only_alternative = trace_evidence({"retrieved_ids": ["a1"], "context_ids": ["a1"]}, found, 3)
    assert only_alternative["retrieval"] == "all" and only_alternative["augmentation"] is True
    part = trace_evidence({"retrieved_ids": ["g1"]}, found, 3)
    assert part["retrieval"] == "some"
