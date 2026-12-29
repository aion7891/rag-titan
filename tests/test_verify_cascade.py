"""Tests for the verification cascade: round trip, closed book, confidence and the decision."""

import pytest

from rag_titan.evaluation.verify import (
    PassageIndex,
    confidence,
    decide,
    round_trip_factor,
    verify_question,
)
from rag_titan.evaluation.verify.prompts import CLOSED_BOOK, ROUND_TRIP
from rag_titan.llm import FunctionLLM

TEXT = "The daily meal allowance is 40 euros. Receipts are needed above 15 euros."
PASSAGES = [{"id": "t.md@0-72", "doc_id": "t.md", "start": 0, "end": len(TEXT), "text": TEXT},
            {"id": "h.md@0-30", "doc_id": "h.md", "start": 0, "end": 30,
             "text": "Hotels must cost under 150 euros a night."}]
INDEX = PassageIndex(PASSAGES)


def record(**changes):
    base = {"id": "g-1", "question": "How much is the daily meal allowance on business trips?",
            "expected_answer": "The daily meal allowance is 40 euros.",
            "required_facts": ["40 euros"], "answerable": True, "task_type": "numeric",
            "expected_evidence": [{"doc_id": "t.md", "start": 0, "end": 37,
                                   "quote": "The daily meal allowance is 40 euros."}],
            "validated": False, "provenance": {}}
    return {**base, **changes}


def verifier(with_evidence, without_evidence="I DO NOT KNOW"):
    """A scripted verifier: one reply for the round trip, one for the closed book."""
    def reply(messages):
        if messages[0]["content"] == ROUND_TRIP["text"]:
            assert "Evidence:" in messages[-1]["content"]
            return with_evidence
        assert messages[0]["content"] == CLOSED_BOOK["text"]
        assert "Evidence" not in messages[-1]["content"]
        return without_evidence
    return FunctionLLM(reply, model="verifier")


def test_an_agreeing_answer_that_needs_the_documents_is_accepted():
    result = verify_question(record(), verifier("The daily meal allowance is 40 euros."), INDEX,
                             same_model=False)
    assert result["decision"] == "accept" and result["confidence"] == 1.0
    checked = result["record"]
    assert checked["validation"] == {"method": "auto", "confidence": 1.0,
                                     "checks": ["quote", "code_checks", "round_trip",
                                                "closed_book", "alternatives", "type"]}
    assert checked["difficulty"] in ("easy", "medium", "hard") and "difficulty_score" in checked
    assert checked["validated"] is False                      # a person has not checked it


def test_a_different_answer_drops_the_question_and_says_why():
    result = verify_question(record(), verifier("It is 25 euros per day."), INDEX, False)
    assert result["decision"] == "drop" and result["confidence"] == 0.0
    assert result["dropped_because"].startswith("round trip: the verifier's answer differs")


def test_a_fluent_answer_with_the_wrong_number_is_not_agreement():
    result = verify_question(record(), verifier("The daily meal allowance is 45 euros."), INDEX,
                             False)
    assert result["decision"] == "drop" and "facts 0%" in result["dropped_because"]


def test_cannot_answer_from_the_evidence_drops_it():
    result = verify_question(record(), verifier("CANNOT ANSWER"), INDEX, False)
    assert result["dropped_because"] == "round trip: the evidence does not answer it"


def test_a_question_answered_without_documents_is_dropped_or_kept_tagged():
    known = verifier("The daily meal allowance is 40 euros.", "It is 40 euros.")
    dropped = verify_question(record(), known, INDEX, False)
    assert dropped["dropped_because"] == "closed book: answered without the documents"
    kept = verify_question(record(), known, INDEX, False, keep_parametric=True)
    assert kept["decision"] == "accept" and kept["tags"] == ["parametric"]


def test_an_agreeing_answer_in_other_words_is_accepted():
    answer = "The meal allowance is 40 euros a day."          # F1 0.8: agrees in other words
    result = verify_question(record(), verifier(answer), INDEX, False)
    assert result["factors"]["round_trip"] == 1.0 and result["decision"] == "accept"


def test_the_same_model_for_writing_and_checking_costs_a_factor():
    result = verify_question(record(), verifier("The daily meal allowance is 40 euros."), INDEX,
                             same_model=True)
    assert result["factors"]["models"] == 0.9 and result["confidence"] == pytest.approx(0.9)


def test_a_numeric_answer_with_a_number_not_in_the_quote_goes_to_review():
    odd = record(expected_answer="The daily meal allowance is 40 euros, 45 on Sundays.")
    result = verify_question(odd, verifier("The daily meal allowance is 40 euros, 45 on "
                                           "Sundays."), INDEX, False)
    assert result["factors"]["type"] == 0.6 and result["decision"] == "review"
    same = verify_question(odd, verifier("The daily meal allowance is 40 euros, 45 on "
                                         "Sundays."), INDEX, same_model=True)
    assert same["decision"] == "drop"                             # 0.6 x 0.9 is below 0.60
    assert same["dropped_because"] == "low confidence: 0.54 (type 0.6, models 0.9)"
    assert "type" in same["record"]["validation"]["checks"]          # every check ran


def test_the_type_is_confirmed_from_the_record():
    plain = record(task_type="procedural", required_facts=["meal allowance"],
                   expected_answer="The meal allowance covers food on trips.")
    result = verify_question(plain, verifier("The meal allowance covers food on trips."),
                             INDEX, False)
    assert result["record"]["task_type"] == "fact"


def test_an_agreeing_round_trip_counts_fully_whatever_its_f1():
    assert [round_trip_factor(f1) for f1 in (0.5, 0.75, 1.0)] == [1.0, 1.0, 1.0]
    with pytest.raises(ValueError, match="between 0 and 1"):
        round_trip_factor(1.5)


def test_confidence_is_the_product_and_the_lines_decide():
    assert confidence({"a": 0.9, "b": 0.5}) == pytest.approx(0.45)
    assert confidence({}) == 1.0
    assert [decide(v) for v in (0.95, 0.9, 0.89, 0.6, 0.59)] == \
        ["accept", "accept", "review", "review", "drop"]
    assert decide(0.7, accept_at=0.7) == "accept"
    with pytest.raises(ValueError, match="thresholds"):
        decide(0.5, accept_at=0.5, review_at=0.8)
