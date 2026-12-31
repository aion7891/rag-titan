"""Tests for analyze(): the whole analysis of one report."""

import copy
import json

import pytest
from fault_pipeline import corpus, golden, many_golden, run_pipeline

from rag_titan.evaluation import RAGEvaluator
from rag_titan.evaluation.analysis import analyze


def run(fault="healthy", **options):
    """Return (report, data, golden records) of one pipeline run."""
    facts = corpus()[1]
    records = options.pop("records", None) or golden(facts)
    data = run_pipeline(fault, records=records, **options)
    return RAGEvaluator(k=5).evaluate(**data), data, records


def test_the_analysis_has_every_part_and_is_plain_json():
    report, data, records = run("reverse_rerank")
    analysis = analyze(report, data, golden=records, k=5)

    assert set(analysis) == {"questions", "task_success", "basis", "intervals", "codes",
                             "failures", "funnel", "unanswerable", "slices", "weakness_map",
                             "coarser", "labels", "notes", "settings", "summary",
                             "outcomes", "critical"}
    assert analysis["critical"] is None                       # no question is marked critical
    assert json.loads(json.dumps(analysis)) == analysis


def test_the_numbers_agree_with_each_other():
    report, data, records = run("reverse_rerank")
    analysis = analyze(report, data, golden=records, k=5)
    questions = analysis["questions"]

    assert questions == {"total": 36, "answerable": 30, "unanswerable": 6, "known": 36,
                         "failed": 30}
    assert sum(analysis["codes"].values()) == questions["failed"] == len(analysis["failures"])
    assert analysis["task_success"]["passed"] == questions["known"] - questions["failed"]
    assert analysis["codes"] == {"RERANK_DROP": 30}
    assert analysis["basis"] == {"required_facts": 30, "abstained": 6}


def test_every_range_holds_its_point_estimate():
    report, data, records = run("healthy")
    analysis = analyze(report, data, golden=records, k=5)
    ranges = analysis["intervals"]

    low, high = ranges["retrieval.recall_at_k"]
    assert low <= report["retrieval"]["summary"]["recall_at_k"] <= high
    low, high = ranges["scorecard.overall"]
    assert low <= report["scorecard"]["overall"]["score"] <= high
    low, high = analysis["task_success"]["interval"]
    assert low <= analysis["task_success"]["rate"] <= high
    assert "generation.latency_ms" not in ranges and "retrieval.query_id" not in ranges


def test_questions_the_documents_cannot_answer_are_reported_apart_from_the_funnel():
    report, data, records = run("never_abstains")
    analysis = analyze(report, data, golden=records, k=5)

    assert analysis["unanswerable"]["answered"] == 6 and analysis["unanswerable"]["rate"] == 1.0
    assert all(row["rate"] == 1.0 for row in analysis["funnel"])
    assert analysis["codes"] == {"FALSE_ANSWER": 6}


def test_without_unanswerable_questions_that_part_is_none():
    report, data, records = run("healthy", records=many_golden(corpus()[1]))
    assert analyze(report, data, golden=records, k=5)["unanswerable"] is None


def test_stages_with_no_data_are_listed_as_coarser():
    queries = [{"id": f"q{n}", "text": "?", "answer": "14 days", "expected_answer": "14 days",
                "required_facts": ["14"]} for n in range(3)]
    report = RAGEvaluator(k=5).evaluate(queries=queries)
    analysis = analyze(report, {"queries": queries}, k=5)
    assert analysis["coarser"] == ["augmentation", "chunking", "reranking", "retrieval"]
    assert analysis["codes"] == {} and analysis["task_success"]["rate"] == 1.0


def test_a_report_with_no_answers_still_gets_a_diagnosis_from_the_evidence():
    queries = [{"id": f"q{n}", "text": "?", "expected_chunk_ids": ["c1"],
                "retrieved_ids": ["c9"]} for n in range(4)]
    report = RAGEvaluator(k=3).evaluate(queries=queries)
    analysis = analyze(report, {"queries": queries}, k=3)
    assert analysis["codes"] == {"RETRIEVAL_MISS": 4}
    assert analysis["basis"] == {"unknown": 4}


def test_it_changes_neither_the_report_nor_the_data():
    report, data, records = run("random_retrieval")
    before = copy.deepcopy((report, data, records))
    analyze(report, data, golden=records, k=5)
    assert (report, data, records) == before


def test_the_same_seed_gives_the_same_analysis():
    report, data, records = run("single_shot")
    first = analyze(report, data, golden=records, k=5, seed=3)
    assert analyze(report, data, golden=records, k=5, seed=3) == first
    assert analyze(report, data, golden=records, k=5, seed=4)["intervals"] != first["intervals"]


def test_slices_come_from_the_golden_metadata_or_the_queries():
    records = many_golden(corpus()[1])
    report, data, _ = run("healthy", records=records)
    with_golden = analyze(report, data, golden=records, k=5)["slices"]
    assert set(with_golden["topic"]) == {entity for entity in
                                         {r["topic"] for r in records}}

    assert "topic" not in analyze(report, data, k=5)["slices"]       # no golden, no topic


def test_the_range_confidence_and_resamples_are_checked():
    report, data, records = run("healthy")
    for options in ({"confidence": 2}, {"resamples": 5}, {"seed": "x"}):
        with pytest.raises(ValueError):
            analyze(report, data, golden=records, **options)


def test_a_stage_is_coarser_only_when_no_question_had_data_for_it():
    queries = [{"id": "q1", "text": "?", "expected_chunk_ids": ["c1"], "retrieved_ids": ["c1"],
                "answer": "14", "expected_answer": "14", "required_facts": ["14"]},
               {"id": "q2", "text": "?", "answer": "14", "expected_answer": "14",
                "required_facts": ["14"]}]
    report = RAGEvaluator(k=3).evaluate(queries=queries)
    assert "retrieval" not in analyze(report, {"queries": queries}, k=3)["coarser"]
