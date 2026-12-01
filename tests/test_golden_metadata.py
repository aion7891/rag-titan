"""Tests for the optional golden metadata and the evidence quote check."""

import pytest

from rag_titan.evaluation import check_golden, load_golden
from rag_titan.evaluation.golden_metadata import KNOWN_METADATA, check_metadata

TEXT = "Flights above 500 euros need approval 14 days before travel. Rail is free."
DOCS = {"travel.md": TEXT}
QUOTE = TEXT[:60]


def record(**extra):
    """A complete golden question with the given extra keys."""
    base = {"id": "q1", "question": "How early is approval needed?",
            "expected_answer": "14 days", "required_facts": ["14"],
            "expected_evidence": [QUOTE]}
    base.update(extra)
    return base


def span(**changes):
    """An offset evidence dict with a saved quote."""
    item = {"doc_id": "travel.md", "start": 0, "end": 60, "quote": QUOTE}
    item.update(changes)
    return item


def problems_of(evidence):
    """check_golden problems of one question whose evidence is `evidence`."""
    return [p["problem"] for p in check_golden([record(expected_evidence=[evidence])],
                                               DOCS)["problems"]]


def test_a_matching_quote_passes():
    assert problems_of(span()) == []


def test_shifted_offsets_are_caught_because_the_quote_no_longer_matches():
    found = problems_of(span(start=1, end=61))
    assert len(found) == 1
    assert "does not match the text of travel.md at 1:61" in found[0]


def test_a_changed_document_is_caught():
    changed = {"travel.md": TEXT.replace("14 days", "21 days")}
    result = check_golden([record(expected_evidence=[span()])], changed)
    assert "does not match" in result["problems"][0]["problem"]


def test_a_span_without_a_quote_still_works_as_before():
    assert problems_of({"doc_id": "travel.md", "start": 0, "end": 60}) == []


def test_a_span_outside_the_document_is_reported_without_a_crash():
    found = problems_of(span(end=999))
    assert found == ["evidence span travel.md@0:999 does not fit inside its document"]


def test_a_plain_quote_still_must_occur_exactly_once():
    assert problems_of("not in the document") == [
        "quote 'not in the document' is not found exactly once"]


def test_no_documents_means_the_quote_is_not_checked():
    assert check_golden([record(expected_evidence=[span(start=5)])])["problems"] == []


def test_the_quote_key_does_not_change_the_gold_span():
    from rag_titan.evaluation.stages.spans import evidence_spans
    assert evidence_spans([span()], DOCS) == evidence_spans([span(quote="other")], DOCS)


@pytest.mark.parametrize("extra", [
    {"task_type": "multi_hop"}, {"difficulty": "hard"}, {"difficulty_score": 0.41},
    {"topic": "travel"}, {"hops": 2}, {"style": "noisy"}, {"weight": 2.5},
    {"smoke": True}, {"validation": {"method": "auto", "confidence": 0.94}},
    {"weight": None}, {"unknown_key": "ignored"},
])
def test_good_metadata_loads(extra):
    assert load_golden([record(**extra)])[0]["id"] == "q1"


@pytest.mark.parametrize("extra, word", [
    ({"difficulty": "Hard"}, "must be one of easy, medium, hard"),
    ({"difficulty_score": 1.5}, "from 0 to 1"),
    ({"weight": 0}, "above 0"),
    ({"weight": True}, "above 0"),
    ({"weight": float("nan")}, "above 0"),
    ({"hops": 0}, "at least 1"),
    ({"hops": 1.5}, "at least 1"),
    ({"smoke": "yes"}, "true or false"),
    ({"validation": "auto"}, "must be a dict"),
    ({"topic": "  "}, "non-empty text"),
    ({"task_type": 3}, "non-empty text"),
])
def test_bad_metadata_names_the_question_and_the_key(extra, word):
    key = next(iter(extra))
    with pytest.raises(ValueError) as error:
        load_golden([record(**extra)])
    assert "'q1'" in str(error.value) and f"'{key}'" in str(error.value)
    assert word in str(error.value)


def test_every_documented_key_is_checked():
    for key in KNOWN_METADATA:
        with pytest.raises(ValueError):
            check_metadata({"id": "x", key: object()})


def test_task_type_keeps_its_free_vocabulary():
    # examples/questions.json already uses "semantic": it must keep loading
    assert load_golden([record(task_type="semantic")])
