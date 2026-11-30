"""Tests for regressions beyond noise, and for the analysis in evaluate_file()."""

import json

import numpy as np
import pytest
from fault_pipeline import corpus, many_golden, run_pipeline

from rag_titan.evaluation import RAGEvaluator, evaluate_file
from rag_titan.evaluation.reports import (
    ReportManager,
    compare_with_baseline,
    find_regressions,
    regressions_beyond_noise,
    summary_text,
    to_markdown,
)
from rag_titan.evaluation.reports.noise import MIN_SHARED

RECORDS = many_golden(corpus()[1])


def report_of(fault="healthy", blind=()):
    return RAGEvaluator(k=5).evaluate(**run_pipeline(fault, records=RECORDS, blind=blind))


def scored(misses, total=60, start=0):
    """A retrieval-only report of `total` questions where the first `misses` find nothing."""
    queries = [{"id": f"q{start + n}", "expected_chunk_ids": ["c1"],
                "retrieved_ids": ["c9"] if n < misses else ["c1"]} for n in range(total)]
    return RAGEvaluator(k=3).evaluate(queries=queries)


@pytest.fixture(scope="module")
def healthy():
    return report_of()


def test_a_big_consistent_drop_is_a_regression_beyond_noise(healthy):
    found = compare_with_baseline(report_of(blind=("berlin.md",)), healthy)
    names = {item["metric"] for item in found["regressions"]}
    assert "retrieval.recall_at_k" in names
    item = next(i for i in found["regressions"] if i["metric"] == "retrieval.recall_at_k")
    assert item["basis"] == "paired" and item["interval"][1] < 0
    assert found["within_noise"] == []


def test_a_drop_the_questions_cannot_confirm_is_within_noise_not_a_regression():
    # 2 of 60 questions now miss: recall fell 3.3 points, more than the 2 point tolerance
    before, after = scored(0), scored(2)
    assert [i["metric"] for i in find_regressions(after, before)].count("retrieval.recall_at_k")

    found = compare_with_baseline(after, before)
    assert "retrieval.recall_at_k" not in {i["metric"] for i in found["regressions"]}
    assert "retrieval.recall_at_k" in {i["metric"] for i in found["within_noise"]}
    low, high = next(i for i in found["within_noise"]
                     if i["metric"] == "retrieval.recall_at_k")["interval"]
    assert low < 0 <= high


def test_enough_misses_become_a_regression():
    found = compare_with_baseline(scored(12), scored(0))
    assert "retrieval.recall_at_k" in {i["metric"] for i in found["regressions"]}


def test_a_small_but_consistent_change_under_the_tolerance_is_not_listed():
    before, after = scored(0, 400), scored(4, 400)           # 1 point worse, very consistent
    assert regressions_beyond_noise(after, before, tolerance=0.02) == []
    assert regressions_beyond_noise(after, before, tolerance=0.005)


def test_fewer_than_20_shared_questions_falls_back_to_the_fixed_tolerance():
    before, after = scored(0, MIN_SHARED - 1), scored(5, MIN_SHARED - 1)
    found = compare_with_baseline(after, before)
    item = next(i for i in found["regressions"] if i["metric"] == "retrieval.recall_at_k")
    assert item["basis"] == "tolerance" and "interval" not in item
    assert found["within_noise"] == []


def test_metrics_without_per_question_values_use_the_fixed_rule(healthy):
    slower = json.loads(json.dumps(healthy))
    slower["retrieval"]["summary"]["p95_latency_ms"] = 900.0
    healthy_copy = json.loads(json.dumps(healthy))
    healthy_copy["retrieval"]["summary"]["p95_latency_ms"] = 100.0
    found = compare_with_baseline(slower, healthy_copy)["regressions"]
    assert [(i["metric"], i["basis"]) for i in found] == [("retrieval.p95_latency_ms",
                                                           "tolerance")]


def test_only_the_questions_in_both_reports_are_compared():
    before = scored(0, 60)
    few_shared = compare_with_baseline(scored(30, 60, start=50), before)       # 10 shared
    many_shared = compare_with_baseline(scored(30, 60, start=20), before)      # 40 shared

    def basis(found):
        return next(i["basis"] for i in found["regressions"]
                    if i["metric"] == "retrieval.recall_at_k")
    assert basis(few_shared) == "tolerance" and basis(many_shared) == "paired"


def test_a_metric_that_is_lower_is_better_is_judged_in_its_own_direction(healthy):
    worse = report_of("truncated_context")
    found = {i["metric"]: i for i in compare_with_baseline(worse, healthy)["regressions"]}
    assert "augmentation.context_recall" in found       # higher is better: fell
    assert found["augmentation.context_recall"]["delta"] < 0
    better = compare_with_baseline(healthy, worse)
    assert "augmentation.context_recall" not in {i["metric"] for i in better["regressions"]}


def test_the_same_report_has_no_regression_and_nothing_within_noise(healthy):
    assert compare_with_baseline(healthy, healthy) == {"regressions": [], "within_noise": []}


def test_the_fixed_find_regressions_is_unchanged(healthy):
    worse = report_of(blind=("berlin.md",))
    assert all("basis" not in item for item in find_regressions(worse, healthy))


def test_the_manager_offers_the_noise_aware_comparison(healthy):
    assert ReportManager().compare_with_baseline(healthy, healthy)["regressions"] == []


# ---- evaluate_file ----

def write(tmp_path, data, name="data.json"):
    path = tmp_path / name
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def test_evaluate_file_adds_the_analysis_when_a_golden_set_is_given(tmp_path):
    data = run_pipeline("reverse_rerank", records=RECORDS)
    golden = write(tmp_path, RECORDS, "golden.json")
    report = evaluate_file(write(tmp_path, data), tmp_path / "r.json", golden=str(golden))

    assert report["analysis"]["codes"] == {"RERANK_DROP": 232, "EMBEDDING_MISS": 8}
    saved = json.loads((tmp_path / "r.json").read_text(encoding="utf-8"))
    assert saved["analysis"]["summary"] == report["analysis"]["summary"]
    assert "## Failed questions by cause" in (tmp_path / "r.md").read_text(encoding="utf-8")


def test_evaluate_file_without_golden_has_no_analysis(tmp_path):
    data = run_pipeline("healthy", records=RECORDS)
    assert "analysis" not in evaluate_file(write(tmp_path, data), tmp_path / "r.json")


def test_baseline_with_enough_questions_lists_noise_apart(tmp_path):
    good = write(tmp_path, run_pipeline("healthy", records=RECORDS), "good.json")
    bad = write(tmp_path, run_pipeline("healthy", records=RECORDS, blind=("berlin.md",)),
                "bad.json")
    evaluate_file(good, tmp_path / "base.json")
    report = evaluate_file(bad, tmp_path / "new.json", baseline=str(tmp_path / "base.json"))

    assert any(item["basis"] == "paired" for item in report["regressions"])
    text = summary_text(report)
    assert "Regressions against the baseline: " in text and "retrieval.recall_at_k" in text
    assert "beyond noise (change" in to_markdown(report)


def test_within_noise_changes_are_reported_but_not_as_regressions():
    after = scored(2)
    after["regressions"] = compare_with_baseline(after, scored(0))["regressions"]
    after["within_noise"] = compare_with_baseline(after, scored(0))["within_noise"]
    text = summary_text(dict(after, root_causes={"first_failing_stage": None}))
    assert "Moved, but within the noise of these questions: " in text
    assert "within the noise of these questions (not counted)" in to_markdown(after)


def test_numbers_are_json_safe(healthy):
    json.dumps(compare_with_baseline(report_of(blind=("berlin.md",)), healthy))
    assert np.isfinite(compare_with_baseline(scored(12), scored(0))["regressions"][0]["delta"])


def test_a_metric_whose_summary_is_not_the_average_of_its_rows_is_not_paired():
    before, after = scored(0), scored(30)
    after["retrieval"]["summary"]["recall_at_k"] += 0.001       # the rows no longer explain it
    found = compare_with_baseline(after, before)["regressions"]
    item = next(i for i in found if i["metric"] == "retrieval.recall_at_k")
    assert item["basis"] == "tolerance"


def test_evaluate_file_keeps_within_noise_changes_apart_from_regressions(tmp_path):
    def data(misses):
        return {"queries": [{"id": f"q{n}", "expected_chunk_ids": ["c1"],
                             "retrieved_ids": ["c9"] if n < misses else ["c1"]}
                            for n in range(60)]}
    evaluate_file(write(tmp_path, data(0), "a.json"), tmp_path / "base.json", k=3)
    report = evaluate_file(write(tmp_path, data(2), "b.json"), tmp_path / "new.json", k=3,
                           baseline=str(tmp_path / "base.json"))

    assert "retrieval.recall_at_k" not in {i["metric"] for i in report["regressions"]}
    assert "retrieval.recall_at_k" in {i["metric"] for i in report["within_noise"]}
    saved = json.loads((tmp_path / "new.json").read_text(encoding="utf-8"))
    assert saved["within_noise"] == report["within_noise"]

    clean = evaluate_file(write(tmp_path, data(0), "c.json"), tmp_path / "same.json", k=3,
                          baseline=str(tmp_path / "base.json"))
    assert "within_noise" not in clean
