"""Tests for code_checks(): the 8 checks code decides alone, with no model."""

import copy

import pytest

from rag_titan.evaluation.brief import load_brief
from rag_titan.evaluation.judge import CHECKS, code_checks
from rag_titan.evaluation.judge.rules import holds_fact

DOCS = {
    "it.md": "# Equipment\n\nEvery laptop must be returned within 20 days after the last "
             "working day. A lost laptop is reported to the help desk within one day.",
    "travel.md": "# Travel\n\nHotels must cost less than 150 euros per night. The meal "
                 "allowance is 40 euros per day.",
    "old.md": "# Appendix\n\nEvery laptop must be returned within 30 days.",
}
QUOTE = "Every laptop must be returned within 20 days after the last working day."


def record(**changes):
    start = DOCS["it.md"].index(QUOTE)
    base = {"id": "g-0001", "question": "How long do I have to return my laptop after leaving?",
            "expected_answer": "Every laptop must be returned within 20 days after the last "
                               "working day.",
            "required_facts": ["20 days"], "answerable": True,
            "expected_evidence": [{"doc_id": "it.md", "start": start,
                                   "end": start + len(QUOTE), "quote": QUOTE}]}
    return {**base, **changes}


def outcomes(result):
    return {name: check["outcome"] for name, check in result["checks"].items()}


def test_a_sound_record_passes_only_what_code_is_sure_of():
    result = code_checks(record(), DOCS)
    assert set(result["checks"]) == set(CHECKS)
    assert outcomes(result) == {
        "correctness": "open", "faithfulness": "pass", "completeness": "open",
        "evidence_fit": "open", "single_answer": "open", "answerable": "pass",
        "clear_question": "open", "fits_brief": "pass"}
    assert result["claims"] == [{"text": QUOTE.rstrip("."), "code": "copied"}]


def test_a_wrong_number_fails_correctness_and_faithfulness_by_code():
    result = code_checks(record(expected_answer="Laptops go back within 25 days.",
                                required_facts=["25 days"]), DOCS)
    assert result["checks"]["correctness"] == {
        "outcome": "fail", "reason": "numbers not in the evidence: 25 days (the evidence "
                                     "says 20 days)"}
    assert result["checks"]["faithfulness"]["outcome"] == "fail"
    assert result["claims"][0]["code"] == "wrong_number"


def test_a_number_worked_out_from_the_evidence_is_left_open():
    start = DOCS["travel.md"].index("Hotels")
    end = len(DOCS["travel.md"])
    result = code_checks(record(
        question="How much more is the hotel limit than the meal allowance?",
        expected_answer="The hotel limit is 110 euros more than the meal allowance.",
        required_facts=["110 euros"],
        expected_evidence=[{"doc_id": "travel.md", "start": start, "end": end,
                            "quote": DOCS["travel.md"][start:end]}]), DOCS)
    assert result["checks"]["correctness"]["outcome"] == "open"
    assert "110 euros" in result["checks"]["correctness"]["reason"]


def test_a_quote_that_is_not_in_the_document_fails_evidence_fit():
    bad = record(expected_evidence=[{"doc_id": "it.md", "start": 0, "end": 9,
                                     "quote": "not there"}])
    result = code_checks(bad, DOCS)
    assert result["checks"]["evidence_fit"]["outcome"] == "fail"
    assert result["checks"]["answerable"]["outcome"] == "open" and result["claims"] == []


def test_a_quote_too_short_for_the_answer_fails_evidence_fit():
    quote = "Every laptop must be returned"
    start = DOCS["it.md"].index(quote)
    result = code_checks(record(expected_evidence=[{"doc_id": "it.md", "start": start,
                                                    "end": start + len(quote),
                                                    "quote": quote}]), DOCS)
    assert result["checks"]["evidence_fit"]["outcome"] == "fail"
    assert "too short" in result["checks"]["evidence_fit"]["reason"]


def test_evidence_that_holds_no_required_fact_fails_evidence_fit():
    other = "The meal allowance is 40 euros per day."
    start = DOCS["travel.md"].index(other)
    moved = record(expected_evidence=[{"doc_id": "travel.md", "start": start,
                                       "end": start + len(other), "quote": other}])
    check = code_checks(moved, DOCS)["checks"]["evidence_fit"]
    assert check == {"outcome": "fail",
                     "reason": "the evidence holds none of the required facts: 20 days"}
    sound = code_checks(record(required_facts=["20 days", "Last Working Day"]), DOCS)
    assert sound["checks"]["evidence_fit"]["outcome"] == "open"      # case aside, both are held
    for fact in ("20-day", "the 20 days limit", "last working day", "day working last"):
        assert holds_fact(fact, QUOTE), fact
    assert not holds_fact("30 days", QUOTE) and not holds_fact("first working day", QUOTE)


def test_missing_required_facts_or_answer_fail_by_code():
    assert outcomes(code_checks(record(required_facts=[]), DOCS))["completeness"] == "fail"
    assert outcomes(code_checks(record(required_facts=["30 days"]),
                                DOCS))["completeness"] == "fail"
    empty = outcomes(code_checks(record(expected_answer="", required_facts=[]), DOCS))
    assert empty["correctness"] == empty["faithfulness"] == empty["completeness"] == "fail"


def test_a_number_in_no_required_fact_is_named_for_the_judges():
    answer = "Every laptop must be returned within 20 days after the last working day."
    result = code_checks(record(expected_answer=answer, required_facts=["last working day"]),
                         DOCS)
    assert result["checks"]["completeness"] == {
        "outcome": "open", "reason": "numbers of the answer in no required fact: 20 days"}


def test_recorded_conflicts_fail_single_answer():
    start = DOCS["old.md"].index("Every")
    conflict = [{"doc_id": "old.md", "start": start, "end": len(DOCS["old.md"]),
                 "answer": "30 days"}]
    result = code_checks(record(conflicting_evidence=conflict), DOCS)
    assert result["checks"]["single_answer"] == {"outcome": "fail",
                                                 "reason": "the documents disagree: old.md"}
    assert result["checks"]["faithfulness"]["outcome"] == "pass"


def test_a_broken_extra_quote_fails_evidence_fit_but_keeps_the_answer_checks():
    wrong = [{"doc_id": "old.md", "start": 0, "end": 5, "quote": "nope!"}]
    result = code_checks(record(expected_answer="Laptops go back within 25 days.",
                                alternative_evidence=wrong), DOCS)
    assert result["checks"]["evidence_fit"]["outcome"] == "fail"
    assert "alternative_evidence" in result["checks"]["evidence_fit"]["reason"]
    assert result["checks"]["correctness"]["outcome"] == "fail"


def test_an_unanswerable_record_leaves_the_answer_checks_out():
    result = code_checks({"id": "u-1", "question": "What is the weekly parking allowance?",
                          "answerable": False}, DOCS)
    checks = outcomes(result)
    assert {checks[name] for name in ("correctness", "faithfulness", "completeness",
                                      "evidence_fit", "single_answer")} == {"n/a"}
    assert checks["answerable"] == "open" and checks["fits_brief"] == "pass"


def test_an_unanswerable_record_with_evidence_fails_its_label():
    result = code_checks(record(answerable=False, expected_answer=None), DOCS)
    assert result["checks"]["answerable"]["outcome"] == "fail"


def test_an_unclear_question_fails_by_the_wording_rules():
    result = code_checks(record(question="What does the passage say about it?"), DOCS)
    assert result["checks"]["clear_question"]["outcome"] == "fail"


def test_keyword_and_noisy_styles_are_not_held_to_the_wording_rules():
    for style in ("keyword", "noisy"):
        result = code_checks(record(question="laptop return days leaving", style=style), DOCS)
        assert result["checks"]["clear_question"]["outcome"] == "n/a"


def test_the_brief_skip_fails_and_code_only_sections_pass():
    assert outcomes(code_checks(record(), DOCS, load_brief("Skip: Equipment")))[
        "fits_brief"] == "fail"
    assert outcomes(code_checks(record(), DOCS, load_brief("Skip: Appendix")))[
        "fits_brief"] == "pass"
    assert outcomes(code_checks(record(), DOCS, load_brief("Who asks: new staff")))[
        "fits_brief"] == "open"


def test_an_unanswerable_question_the_brief_asked_for_fits_it():
    brief = load_brief("Who asks: new staff. Out of scope: Salaries and bonuses")
    asked = {"id": "u-1", "question": "Is there a bonus for referring a friend?",
             "answerable": False, "provenance": {"out_of_scope": "Salaries and bonuses"}}
    result = code_checks(asked, DOCS, brief)["checks"]["fits_brief"]
    assert result == {"outcome": "pass",
                      "reason": "written for the brief's Out of scope: Salaries and bonuses"}
    other = dict(asked, provenance={"out_of_scope": "Pension plans"})
    assert outcomes(code_checks(other, DOCS, brief))["fits_brief"] == "open"
    answerable = dict(asked, answerable=True)                 # only unanswerable ones
    assert outcomes(code_checks(answerable, DOCS, brief))["fits_brief"] != "pass"


def test_the_same_record_always_gives_the_same_result_and_is_not_changed():
    original = record(expected_answer="Laptops go back within 25 days.")
    kept = copy.deepcopy(original)
    assert code_checks(original, DOCS) == code_checks(original, DOCS)
    assert original == kept


def test_documents_are_required():
    with pytest.raises(ValueError, match="needs the documents"):
        code_checks(record(), None)
