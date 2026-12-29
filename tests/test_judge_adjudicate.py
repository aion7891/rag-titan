"""Tests for the adjudicator's decisions: a pass needs proof, a fail needs a reason."""

from judge_fakes import QUOTE, record, view_of

from rag_titan.evaluation.judge.adjudicate import adjudication_message, check_decisions

DISPUTED = ["correctness", "single_answer", "answerable", "clear_question"]


def decide(*items, item=None):
    item = item or record(expected_answer=QUOTE)
    dropped = []
    found = check_decisions({"decisions": list(items)}, item, view_of(item), DISPUTED, dropped)
    return found, dropped


def test_a_pass_needs_the_words_that_prove_it():
    found, _ = decide({"check": "correctness", "outcome": "pass",
                       "quote": "returned within 20 days", "passage": 1})
    assert found["correctness"]["outcome"] == "pass"
    assert found["correctness"]["passage"] == "it.md@0-486"
    found, dropped = decide({"check": "correctness", "outcome": "pass", "reason": "looks right"})
    assert found["correctness"]["outcome"] == "unsure" and dropped


def test_a_fail_of_something_missing_needs_only_a_reason():
    found, _ = decide({"check": "correctness", "outcome": "fail",
                       "reason": "the evidence never mentions a box"})
    assert found["correctness"]["outcome"] == "fail"
    found, dropped = decide({"check": "correctness", "outcome": "fail"})
    assert found["correctness"]["outcome"] == "unsure"
    assert dropped == [{"what": "adjudicator correctness", "why": "a fail needs a reason"}]


def test_single_answer_quotes_the_answer_both_ways():
    found, _ = decide({"check": "single_answer", "outcome": "fail",
                       "quote": "returned within 30 days", "passage": 7})
    assert found["single_answer"]["passage"] == "old.md@0-399"       # found by its words
    found, _ = decide({"check": "single_answer", "outcome": "fail", "reason": "two rules"})
    assert found["single_answer"]["outcome"] == "unsure"


def test_answerable_needs_a_quote_only_when_the_documents_answer():
    unanswerable = {"id": "u-1", "question": "What is the weekly parking allowance for staff?",
                    "answerable": False}
    found, _ = decide({"check": "answerable", "outcome": "pass", "reason": "nothing on it"},
                      item=unanswerable)
    assert found["answerable"]["outcome"] == "pass"
    found, _ = decide({"check": "answerable", "outcome": "fail", "reason": "it is there"},
                      item=unanswerable)
    assert found["answerable"]["outcome"] == "unsure"


def test_clear_question_needs_a_reason_only_and_unknown_or_extra_checks_are_ignored():
    found, dropped = decide({"check": "clear_question", "outcome": "Pass", "reason": "plain"},
                            {"check": "fits_brief", "outcome": "fail", "reason": "not asked"},
                            {"check": "clear_question", "outcome": "fail", "reason": "late"},
                            {"check": "single_answer", "outcome": "maybe"})
    assert found["clear_question"]["outcome"] == "pass" and "fits_brief" not in found
    assert found["single_answer"]["outcome"] == "unsure"
    assert dropped == [{"what": "adjudicator single_answer", "why": "unknown outcome 'maybe'"}]


def test_the_message_shows_only_the_disputes_and_a_template_for_them():
    view = view_of(record(expected_answer=QUOTE))
    message = adjudication_message(view, ["clear_question"], {"clear": {"label": "yes"}}, {})
    assert "DISPUTED CHECKS:\n- clear_question: a person understands" in message
    assert 'CHECKER A SAID:\n{"clear": {"label": "yes"}}' in message
    assert "CHECKER B SAID:\nno label" in message
    assert '{"decisions": [{"check": "clear_question", "outcome": ""' in message
