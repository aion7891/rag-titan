"""Tests for the other evidence of a golden question: alternative, related, conflicting."""

import pytest

from rag_titan.evaluation import check_golden, load_golden

DOCUMENTS = {"hr.md": "The daily meal allowance is 40 euros.",
             "travel.md": "Every traveller gets a meal allowance of 40 euros a day."}


def record(**changes):
    base = {"id": "g-1", "question": "How much is the daily meal allowance?",
            "expected_answer": "40 euros.", "required_facts": ["40 euros"],
            "expected_evidence": [{"doc_id": "hr.md", "start": 0, "end": 37,
                                   "quote": DOCUMENTS["hr.md"]}]}
    return {**base, **changes}


def test_a_golden_set_without_other_evidence_loads_as_before():
    assert load_golden([record()]) == [record()]


def test_good_other_evidence_has_no_problem():
    alternative = {"doc_id": "travel.md", "start": 22, "end": 56,
                   "quote": DOCUMENTS["travel.md"][22:56]}
    checked = check_golden([record(alternative_evidence=[alternative],
                                   related_evidence=[{"doc_id": "travel.md", "start": 0,
                                                      "end": 21}])], DOCUMENTS)
    assert checked["problems"] == []


@pytest.mark.parametrize("value", ["travel.md", [{"doc_id": "travel.md", "start": 1}],
                                   [{"doc_id": "travel.md", "start": True, "end": 5}], [3]])
def test_a_wrong_shape_is_refused_when_loading(value):
    with pytest.raises(ValueError, match="'g-1': 'related_evidence' must be a list of"):
        load_golden([record(related_evidence=value)])


def test_a_quote_that_no_longer_matches_its_document_is_a_problem():
    moved = {"doc_id": "travel.md", "start": 0, "end": 10, "quote": "meal allowance"}
    outside = {"doc_id": "travel.md", "start": 50, "end": 500}
    problems = check_golden([record(alternative_evidence=[moved],
                                    conflicting_evidence=[outside])], DOCUMENTS)["problems"]
    assert [p["problem"].split(":")[0] for p in problems] == ["alternative_evidence",
                                                              "conflicting_evidence"]
    assert "does not match the text of travel.md" in problems[0]["problem"]


def test_an_unanswerable_question_with_an_alternative_is_a_problem():
    span = {"doc_id": "travel.md", "start": 0, "end": 10}
    problems = check_golden([{"id": "u-1", "question": "Is there a pet allowance?",
                              "answerable": False, "alternative_evidence": [span]}])["problems"]
    assert [p["problem"] for p in problems] == ["marked unanswerable but has alternative_evidence"]
