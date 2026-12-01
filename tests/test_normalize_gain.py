"""A reranker that drops every relevant chunk must give a report, not a crash."""

import pytest

from rag_titan.evaluation import RAGEvaluator
from rag_titan.evaluation.scoring.normalize import normalize


def test_a_gain_of_minus_one_scores_zero_instead_of_dividing_by_zero():
    assert normalize(-1.0, "gain") == 0.0


@pytest.mark.parametrize("direction, value, score", [
    ("high", 0.7, 0.7), ("low", 0.25, 0.75), ("ratio", 0.25, 0.8), ("fragmentation", 2, 0.5),
    ("cos_high", 0.0, 0.5), ("cos_low", 0.0, 0.5), ("cos_distance", 1.0, 0.5),
    ("margin", 0.2, 0.7), ("gain", 0.5, 0.75),
])
def test_every_direction_keeps_its_formula(direction, value, score):
    assert normalize(value, direction) == pytest.approx(score)


def test_a_reranker_that_pushes_the_only_relevant_chunk_out_still_gets_a_report():
    query = {"id": "q1", "expected_chunk_ids": ["c1"], "retrieved_ids": ["c1", "c2"],
             "reranked_ids": ["c2"]}
    report = RAGEvaluator(k=3).evaluate(queries=[query])

    assert report["reranking"]["summary"]["ndcg_gain"] == -1.0
    # a very low score on the 0 to 100 scale
    assert report["scorecard"]["stages"]["reranking"]["score"] < 5
