"""Tests for gold_above_distractors: is the right chunk ranked above every look-alike?"""

import pytest

from rag_titan.evaluation import evaluate_any
from rag_titan.evaluation.scoring import ScoreAggregator
from rag_titan.evaluation.stages import RerankingEvaluator, RetrievalEvaluator
from rag_titan.evaluation.stages.answer_ways import distractor_ids, gold_above_distractors

QUERY = {"id": "q1", "expected_chunk_ids": ["gold"], "related_chunk_ids": ["near", "far"]}
CHUNKS = [{"id": name, "text": name} for name in ("gold", "near", "far", "other", "alt")]


def test_the_gold_must_come_before_every_distractor_in_the_whole_list():
    assert gold_above_distractors(["other", "gold", "near"], QUERY) == 1.0
    assert gold_above_distractors(["near", "gold"], QUERY) == 0.0
    assert gold_above_distractors(["other", "far", "x", "gold"], QUERY) == 0.0
    assert gold_above_distractors(["near", "far"], QUERY) == 0.0       # the gold is not found
    assert gold_above_distractors(["other"], QUERY) == 0.0
    assert gold_above_distractors(["gold"], QUERY) == 1.0              # no distractor retrieved


def test_an_alternative_answers_too_and_a_related_gold_chunk_is_no_distractor():
    query = {**QUERY, "alternative_chunk_ids": [["alt"]], "related_chunk_ids": ["gold", "near"]}
    assert distractor_ids(query) == ["near"]
    assert gold_above_distractors(["alt", "near"], query) == 1.0
    assert gold_above_distractors(["near", "alt"], query) == 0.0
    only_gold = {**QUERY, "related_chunk_ids": ["gold"]}
    assert distractor_ids(only_gold) == []
    assert gold_above_distractors(["gold"], only_gold) is None
    assert gold_above_distractors(["gold"], {"id": "q", "expected_chunk_ids": ["gold"]}) is None


def test_retrieval_scores_it_only_for_queries_with_distractors():
    queries = [{**QUERY, "retrieved_ids": ["gold", "near"]},
               {**QUERY, "id": "q2", "retrieved_ids": ["near", "other", "x", "y", "z", "gold"]},
               {"id": "q3", "expected_chunk_ids": ["gold"], "retrieved_ids": ["gold"]},
               {**QUERY, "id": "q4", "retrieved_ids": ["other", "x", "gold", "near"]}]
    result = RetrievalEvaluator().evaluate(CHUNKS, queries, k=2)
    # q4: the whole list counts, so a gold below rank K but above the distractors is 1.0
    assert [scores.get("gold_above_distractors") for scores in result["per_query"]] == [
        1.0, 0.0, None, 1.0]
    assert "gold_above_distractors" not in result["per_query"][2]
    assert result["summary"]["gold_above_distractors"] == pytest.approx(2 / 3)
    plain = RetrievalEvaluator().evaluate(CHUNKS, queries[2:3], k=2)
    assert "gold_above_distractors" not in plain["summary"]


def test_reranking_scores_the_order_after_the_reranker():
    queries = [{**QUERY, "retrieved_ids": ["near", "gold"], "reranked_ids": ["gold", "near"]},
               {**QUERY, "id": "q2", "retrieved_ids": ["gold", "far"],
                "reranked_ids": ["far", "gold"]},
               {**QUERY, "id": "q3", "retrieved_ids": ["gold"], "reranked_ids": ["gold"]}]
    result = RerankingEvaluator().evaluate(queries, k=2)
    assert [scores["gold_above_distractors"] for scores in result["per_query"]] == [
        1.0, 0.0, 1.0]
    assert result["summary"]["gold_above_distractors"] == pytest.approx(2 / 3)
    plain = [{"id": "q", "expected_chunk_ids": ["gold"], "reranked_ids": ["gold"]}]
    assert "gold_above_distractors" not in RerankingEvaluator().evaluate(plain)["summary"]


def test_the_scorecard_counts_it_only_when_measured():
    base = {"query_count": 1, "ndcg_at_k": 1.0, "mrr_at_k": 1.0}
    cards = [ScoreAggregator().evaluate({"reranking": {"summary": summary}})["stages"]["reranking"]
             for summary in (base, {**base, "gold_above_distractors": 0.25})]
    assert "gold_above_distractors" not in cards[0]["missing_metrics"]
    assert "gold_above_distractors" not in cards[0]["metric_breakdown"]
    assert cards[1]["metrics_expected"] == cards[0]["metrics_expected"] + 1
    assert cards[1]["metric_breakdown"]["gold_above_distractors"]["normalized_score"] == 0.25
    assert cards[1]["score"] < cards[0]["score"]
    ScoreAggregator(metric_weights={"retrieval": {"gold_above_distractors": 1}})


DOCS = {"laptop.md": "A lost laptop must be reported within 24 hours.",
        "phone.md": "A lost phone must be reported within 48 hours."}
RECORD = {"id": "g1", "question": "How soon must a lost laptop be reported?",
          "expected_answer": "Within 24 hours.", "required_facts": ["24 hours"],
          "expected_evidence": [{"doc_id": "laptop.md", "start": 0,
                                 "end": len(DOCS["laptop.md"])}],
          "related_evidence": [{"doc_id": "phone.md", "start": 0, "end": len(DOCS["phone.md"])}]}


def finds(*doc_ids):
    """An outside system that retrieves these documents, in this order."""
    found = [{"text": DOCS[doc_id], "doc_id": doc_id} for doc_id in doc_ids]
    return lambda question: {"answer": "Within 24 hours.", "retrieved": found, "context": found}


def test_a_golden_distractor_reaches_the_report_through_evaluate():
    good = evaluate_any(finds("laptop.md", "phone.md"), [RECORD], documents=DOCS, show=False)
    bad = evaluate_any(finds("phone.md", "laptop.md"), [RECORD], documents=DOCS, show=False)
    assert good["retrieval"]["summary"]["gold_above_distractors"] == 1.0
    assert bad["retrieval"]["summary"]["gold_above_distractors"] == 0.0
    plain = {key: value for key, value in RECORD.items() if key != "related_evidence"}
    report = evaluate_any(finds("phone.md", "laptop.md"), [plain], documents=DOCS, show=False)
    assert "gold_above_distractors" not in report["retrieval"]["summary"]
