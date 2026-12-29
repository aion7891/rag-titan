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


def test_answerable_is_a_yes_or_no_that_code_turns_into_pass_or_fail():
    unanswerable = {"id": "u-1", "question": "What is the weekly parking allowance for staff?",
                    "answerable": False}
    found, _ = decide({"check": "answerable", "found_in_passages": "no",
                       "reason": "nothing on it"}, item=unanswerable)
    assert found["answerable"]["outcome"] == "pass"
    marked_unanswerable = record(answerable=False, expected_evidence=[], required_facts=[])
    found, _ = decide({"check": "answerable", "found_in_passages": "Yes",
                       "quote": "returned within 20 days", "passage": 1},
                      item=marked_unanswerable)
    assert found["answerable"]["outcome"] == "fail"           # a passage answers it after all
    found, _ = decide({"check": "answerable", "found_in_passages": "yes",
                       "quote": "returned within 20 days", "passage": 1})
    assert found["answerable"]["outcome"] == "pass"
    found, _ = decide({"check": "answerable", "found_in_passages": "no", "reason": "not there"})
    assert found["answerable"]["outcome"] == "fail"


def test_answerable_yes_needs_a_real_quote_and_an_outcome_is_not_read():
    unanswerable = {"id": "u-1", "question": "What is the weekly parking allowance for staff?",
                    "answerable": False}
    found, dropped = decide({"check": "answerable", "found_in_passages": "yes",
                             "reason": "it is there"}, item=unanswerable)
    assert found["answerable"]["outcome"] == "unsure" and "no passage" in dropped[0]["why"]
    # the mix-up B3 found: "pass" with the words that answer it, on an unanswerable record
    found, dropped = decide({"check": "answerable", "outcome": "pass",
                             "quote": "returned within 20 days", "passage": 1},
                            item=record(answerable=False, expected_evidence=[],
                                        required_facts=[]))
    assert found["answerable"]["outcome"] == "unsure"
    assert dropped[0]["why"] == "found_in_passages is None, not yes or no (outcome 'pass' is " \
                                "not read)"
    found, _ = decide({"check": "answerable", "outcome": "no"}, item=unanswerable)
    assert found["answerable"]["outcome"] == "unsure"         # only found_in_passages is read
    found, dropped = decide({"check": "answerable", "found_in_passages": "unsure",
                             "outcome": "fail"})
    assert found["answerable"]["outcome"] == "unsure" and dropped == []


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


def test_the_answerable_check_asks_yes_or_no_in_a_field_of_its_own():
    said = adjudication_message(view_of(record(expected_answer=QUOTE)),
                                ["answerable", "clear_question"], {}, {})
    assert "- answerable: does any passage answer the question? found_in_passages yes" in said
    assert '{"check": "answerable", "found_in_passages": "", "quote": ""' in said
    assert '{"check": "clear_question", "outcome": "", "quote": ""' in said
    assert said.endswith("Outcomes: pass or fail or unsure; found_in_passages: yes or no or "
                         "unsure")
    said = adjudication_message(view_of(record(expected_answer=QUOTE)), ["clear_question"], {},
                                {})
    assert said.endswith("Outcomes: pass or fail or unsure")
