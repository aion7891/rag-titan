"""Tests for slices: the pass rate of each kind of question."""

import pytest

from rag_titan.evaluation.analysis.intervals import wilson_interval
from rag_titan.evaluation.analysis.slices import (
    MIN_SLICE,
    build_slices,
    known,
    question_metadata,
    slice_keys,
)


def record(name, code=None, outcome=None, answerable=True):
    """One attribute_failures() record: a pass (outcome True), a failure (code) or unknown."""
    if code is None and outcome is None:
        outcome = True
    return {"id": name, "answerable": answerable, "outcome": outcome, "basis": "x",
            "code": code, "stage": None, "evidence_lost": None, "skipped": []}


def group(prefix, passed, failed, code="WRONG_ANSWER"):
    """records and metadata of `passed` + `failed` questions with task_type = prefix."""
    records = [record(f"{prefix}{n}") for n in range(passed)]
    records += [record(f"{prefix}f{n}", code=code, outcome=False) for n in range(failed)]
    return records, {r["id"]: {"task_type": prefix, "answerable": True} for r in records}


def test_metadata_comes_from_golden_and_falls_back_to_the_query():
    golden = [{"id": "q1", "question": "?", "task_type": "fact", "difficulty": "hard"}]
    queries = [{"id": "q1", "style": "noisy", "task_type": "ignored"}, {"id": "q2", "topic": "t"}]
    found = question_metadata(golden, queries)
    assert found["q1"] == {"task_type": "fact", "difficulty": "hard", "style": "noisy",
                           "answerable": True}
    assert found["q2"] == {"topic": "t", "answerable": True}


def test_answerable_is_always_a_key_and_unanswerable_questions_are_a_slice():
    found = question_metadata(None, [{"id": "a"}, {"id": "b", "answerable": False}])
    assert found["a"]["answerable"] is True and found["b"]["answerable"] is False


def test_slice_keys_are_the_ones_the_questions_have_unless_given():
    metadata = {"q1": {"topic": "t", "answerable": True}}
    assert slice_keys(metadata) == ["topic", "answerable"]
    assert slice_keys(metadata, ["difficulty"]) == ["difficulty"]


def test_a_slice_counts_passed_and_failed_with_a_wilson_range():
    first, meta1 = group("fact", passed=45, failed=15)
    second, meta2 = group("multi_hop", passed=12, failed=48)
    slices = build_slices(first + second, {**meta1, **meta2}, ["task_type"])["task_type"]

    assert (slices["fact"]["n"], slices["fact"]["failed"]) == (60, 15)
    assert slices["fact"]["pass_rate"] == pytest.approx(0.75)
    assert slices["fact"]["interval"] == wilson_interval(45, 60)
    assert slices["multi_hop"]["pass_rate"] == pytest.approx(0.2)
    assert slices["fact"]["ranked"] and slices["multi_hop"]["ranked"]


def test_a_slice_under_30_questions_is_shown_but_not_ranked():
    small, meta1 = group("rare", passed=5, failed=MIN_SLICE - 6)
    big, meta2 = group("common", passed=MIN_SLICE, failed=0)
    slices = build_slices(small + big, {**meta1, **meta2}, ["task_type"])["task_type"]
    assert slices["rare"]["n"] == MIN_SLICE - 1 and slices["rare"]["ranked"] is False
    assert slices["common"]["ranked"] is True


def test_questions_with_an_unknown_result_are_left_out():
    unknown = dict(record("b"), outcome=None)
    records = [record("a"), unknown, record("c", code="X", outcome=False)]
    assert [r["id"] for r in known(records)] == ["a", "c"]


def test_a_failure_with_unknown_answer_still_counts_when_evidence_was_lost():
    lost = record("q", code="RETRIEVAL_MISS", outcome=None)
    assert known([lost]) == [lost]


def test_a_key_with_one_value_makes_no_slice_and_questions_without_it_are_skipped():
    records = [record("a"), record("b"), record("c")]
    metadata = {"a": {"topic": "x"}, "b": {"topic": "x"}, "c": {}}
    assert build_slices(records, metadata, ["topic"]) == {}

    metadata = {"a": {"topic": "x"}, "b": {"topic": "y"}, "c": {}}
    assert sum(s["n"] for s in build_slices(records, metadata, ["topic"])["topic"].values()) == 2


def test_values_are_text_keys_so_a_report_can_be_saved_as_json():
    import json
    records = [record("a"), record("b")]
    metadata = {"a": {"hops": 1}, "b": {"hops": 2}}
    slices = build_slices(records, metadata, ["hops"])
    assert set(slices["hops"]) == {"1", "2"}
    json.dumps(slices)
