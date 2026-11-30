"""Tests for compare_reports(): is B really better than A, or is it noise?"""

import json

import pytest
from test_evaluate_any import DOCUMENTS, RECORDS, outside_rag

from rag_titan.evaluation import evaluate_any
from rag_titan.evaluation.analysis import compare_reports

TOP_1 = evaluate_any(outside_rag("single_shot"), RECORDS, documents=DOCUMENTS, show=False)
TOP_5 = evaluate_any(outside_rag("healthy"), RECORDS, documents=DOCUMENTS, show=False)


def rows(result):
    return {row["metric"]: row for row in result["rows"]}


def test_the_better_setup_is_named_with_a_range_that_excludes_zero():
    found = rows(compare_reports(TOP_1, TOP_5, names=["top-1", "top-5"]))
    for metric in ("task_success", "retrieval.recall_at_k", "generation.answer_f1"):
        assert found[metric]["verdict"] == "top-5 better", metric
        assert found[metric]["interval"][0] > 0
    assert found["task_success"]["p_value"] < 0.001


def test_swapping_the_reports_swaps_the_verdict_and_the_sign():
    found = rows(compare_reports(TOP_5, TOP_1, names=["top-5", "top-1"]))
    assert found["retrieval.recall_at_k"]["verdict"] == "top-5 better"
    assert found["retrieval.recall_at_k"]["difference"] < 0


def test_the_same_report_twice_is_within_noise_with_no_difference():
    found = rows(compare_reports(TOP_5, TOP_5))
    paired = [row for row in found.values() if row["interval"] is not None]
    assert paired and all(row["verdict"] == "within noise" and row["difference"] == 0
                          for row in paired)


def test_latency_has_no_per_question_values_so_only_the_direction_is_given():
    row = rows(compare_reports(TOP_1, TOP_5))["end_to_end.p95_latency_ms"]
    assert row["interval"] is None and row["verdict"] in ("slower", "faster", "same")


def test_the_overall_score_is_shown_without_a_verdict():
    row = rows(compare_reports(TOP_1, TOP_5))["overall_score"]
    assert row["verdict"] is None and row["difference"] == pytest.approx(row["b"] - row["a"])


def report(values, stage="augmentation", key="context_noise"):
    """A small report with one per-question metric."""
    per_query = [{"query_id": f"q{n}", key: value} for n, value in enumerate(values)]
    return {stage: {"summary": {key: sum(values) / len(values)}, "per_query": per_query}}


def test_a_metric_where_lower_is_better_is_judged_in_its_own_direction():
    noisy, clean = report([0.6] * 30), report([0.2] * 30)
    row = rows(compare_reports(noisy, clean, names=["old", "new"],
                               metrics=["augmentation.context_noise"]))
    assert row["augmentation.context_noise"]["verdict"] == "new better"


def test_fewer_than_20_shared_questions_get_no_verdict():
    row = rows(compare_reports(report([0.6] * 10), report([0.2] * 10),
                               metrics=["augmentation.context_noise"]))
    assert row["augmentation.context_noise"]["verdict"] == "too few shared questions (10)"
    assert row["augmentation.context_noise"]["interval"] is None


def test_only_the_shared_questions_are_paired():
    first, second = report([0.6] * 30), report([0.2] * 30)
    for row in second["augmentation"]["per_query"][:20]:
        row["query_id"] += "-other"
    found = rows(compare_reports(first, second, metrics=["augmentation.context_noise"]))
    assert found["augmentation.context_noise"]["shared"] == 10


def test_without_an_analysis_there_is_no_task_success_row():
    plain = {key: value for key, value in TOP_5.items() if key != "analysis"}
    assert "task_success" not in rows(compare_reports(plain, TOP_5))


def test_slices_ranked_in_both_reports_are_compared():
    result = compare_reports(TOP_1, TOP_5, names=["top-1", "top-5"])
    assert result["slices"]["answerable"][0]["value"] == "True"
    assert "By answerable (pass rate change, slices of 30+ questions): answerable +" in \
        result["summary"]


def test_the_text_table_and_the_json_are_complete():
    result = compare_reports(TOP_1, TOP_5, names=["top-1", "top-5"])
    head, *lines = result["summary"].split("\n")
    assert "top-1" in head and "top-5" in head and "verdict" in head
    assert any(line.startswith("generation.required_fact_coverage ") for line in lines)
    assert "McNemar on 36 shared questions: p < 0.001" in result["summary"]
    assert json.loads(json.dumps(result)) == result


def test_metrics_choose_the_rows():
    found = rows(compare_reports(TOP_1, TOP_5, metrics=["retrieval.hit_at_k", "nope.x"]))
    assert set(found) == {"task_success", "overall_score", "retrieval.hit_at_k"}


@pytest.mark.parametrize("names", [["a"], ["a", "a"], ["a", ""], ["a", 3]])
def test_names_must_be_two_different_texts(names):
    with pytest.raises(ValueError, match="two different texts"):
        compare_reports(TOP_1, TOP_5, names=names)


def test_the_analysis_lists_every_question_as_passed_failed_or_unknown():
    outcomes = TOP_1["analysis"]["outcomes"]
    failed = {item["id"] for item in TOP_1["analysis"]["failures"]}
    assert len(outcomes) == len(RECORDS)
    assert {item["id"] for item in outcomes if item["passed"] is False} == failed


def with_outcomes(passed):
    """A report whose analysis lists these outcomes (True, False or None per question)."""
    return {"analysis": {"outcomes": [{"id": f"q{n}", "passed": value}
                                      for n, value in enumerate(passed)]}}


def test_questions_with_an_unknown_result_are_left_out_of_the_pairing():
    first = with_outcomes([True] * 25 + [None] * 5)
    second = with_outcomes([True] * 20 + [False] * 5 + [None] * 5)
    row = rows(compare_reports(first, second))["task_success"]
    assert row["shared"] == 25 and row["a"] == 1.0 and row["b"] == 0.8


def test_a_slice_under_30_questions_is_not_compared():
    result = compare_reports(TOP_1, TOP_5)
    assert [row["value"] for row in result["slices"]["answerable"]] == ["True"]


def test_slices_that_did_not_change_are_not_listed():
    summary = compare_reports(TOP_5, TOP_5)["summary"]
    assert "By answerable (pass rate change, slices of 30+ questions): no change" in summary


def test_a_question_lost_before_any_answer_counts_as_failed_not_unknown():
    from rag_titan.evaluation import RAGEvaluator, analyze
    queries = [{"id": f"q{n}", "expected_chunk_ids": ["c1"], "retrieved_ids": ["c9"]}
               for n in range(3)]
    report = RAGEvaluator(k=3).evaluate(queries=queries)
    outcomes = analyze(report, {"queries": queries}, k=3)["outcomes"]
    assert [item["passed"] for item in outcomes] == [False, False, False]
