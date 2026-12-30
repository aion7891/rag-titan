"""Tests for the panel: two blind judges, then an adjudicator only for what they dispute."""

import json

import pytest
from judge_fakes import DOCS, QUOTE, Judge, index, record

from rag_titan.evaluation.judge import code_checks
from rag_titan.evaluation.judge.panel import judge_record
from rag_titan.evaluation.judge.prompts import ADJUDICATE
from rag_titan.evaluation.judge.reasons import reason_of


def clean(**changes):
    """A reply that passes every open check of the clean record."""
    base = {"claims": [{"n": 1, "label": "supported", "quote": "returned within 20 days"}],
            "answers_question": {"label": "yes", "reason": "it gives the time"},
            "facts": [{"n": 1, "label": "in_evidence", "quote": "within 20 days"}],
            "missing_key_facts": [], "evidence_proves": {"label": "yes", "reason": "it does"},
            "single_answer": {"label": "yes", "quote": "", "passage": 0},
            "clear": {"label": "yes", "reason": "UNIQUE-REASON-OF-A"}}
    return {**base, **changes}


def run(a, b, referee=None, item=None):
    models = {"judge": a.llm, "reviewer": b.llm}
    if referee:
        models["adjudicator"] = referee.llm
    return judge_record(item or record(expected_answer=QUOTE), DOCS, index(), models)


def test_two_judges_that_agree_pass_the_record_without_the_adjudicator():
    referee = Judge({"decisions": []})
    verdict = run(Judge(clean()), Judge(clean()), referee)
    assert verdict["status"] == "pass" and verdict["score"] == 1.0
    assert referee.sent == referee.asked_clear == []
    assert verdict["calls"] == {"judge": 2, "reviewer": 2, "adjudicator": 0}   # labels, clear
    assert verdict["decided_by"]["faithfulness"] == "code"          # copied: code passed it
    assert verdict["decided_by"]["correctness"] == "judges" and verdict["reasons"] == []


def test_the_reviewer_is_blind_it_gets_the_same_message_as_the_judge():
    a, b = Judge(clean()), Judge(clean())
    run(a, b)
    assert a.sent[0] == b.sent[0] and a.asked_clear == b.asked_clear
    assert "UNIQUE-REASON-OF-A" not in json.dumps(b.sent + b.asked_clear)


def test_two_judges_that_both_fail_a_check_make_it_fix_with_a_reason():
    other = {"label": "no", "quote": "returned within 30 days", "passage": 2}
    verdict = run(Judge(clean(single_answer=other)), Judge(clean(single_answer=other)))
    assert verdict["status"] == "fix" and verdict["scores"]["single_answer"] == 0.0
    assert verdict["reasons"] == [{"check": "single_answer",
                                   "reason": "single_answer: no: returned within 30 days"}]


def test_a_dispute_goes_to_the_adjudicator_alone_and_its_proof_decides():
    other = {"label": "no", "quote": "returned within 30 days", "passage": 2}
    referee = Judge({"decisions": [{"check": "single_answer", "outcome": "fail",
                                    "quote": "returned within 30 days", "passage": 2}]})
    verdict = run(Judge(clean()), Judge(clean(single_answer=other)), referee)
    message = referee.sent[0][-1]["content"]
    assert referee.sent[0][0]["content"] == ADJUDICATE["text"]
    assert "DISPUTED CHECKS:\n- single_answer:" in message and "- correctness" not in message
    assert "CHECKER A SAID:" in message and "CHECKER B SAID:" in message
    assert verdict["decided_by"]["single_answer"] == "adjudicator"
    assert verdict["scores"]["single_answer"] == 0.0 and verdict["status"] == "fix"
    assert "the adjudicator: returned within 30 days" in verdict["reasons"][0]["reason"]


def test_an_adjudicated_fail_keeps_the_failing_judge_score():
    half = [{"n": 1, "label": "supported", "quote": "returned within 20 days"},
            {"n": 2, "label": "not_in_evidence", "quote": ""}]
    full = [half[0], {"n": 2, "label": "supported", "quote": "returned within 20 days"}]
    referee = Judge({"decisions": [{"check": "faithfulness", "outcome": "fail",
                                    "reason": "no box in the evidence"}]})
    verdict = run(Judge(clean(claims=half)), Judge(clean(claims=full)), referee, item=record())
    assert verdict["decided_by"]["faithfulness"] == "adjudicator"
    assert verdict["scores"]["faithfulness"] == 0.5


def test_the_adjudicator_can_clear_a_check_one_judge_failed():
    referee = Judge({"label": "yes", "reason": "plain words"})
    verdict = run(Judge(clean()), Judge(clean(clear={"label": "no"})), referee)
    assert verdict["scores"]["clear_question"] == 1.0 and verdict["status"] == "pass"
    assert referee.sent == [] and len(referee.asked_clear) == 1     # clarity only, apart


def test_a_decision_without_real_proof_is_unsure_and_a_person_decides():
    other = {"label": "no", "quote": "returned within 30 days", "passage": 2}
    referee = Judge({"decisions": [{"check": "single_answer", "outcome": "pass",
                                    "quote": "only one rule exists", "passage": 1}]})
    verdict = run(Judge(clean()), Judge(clean(single_answer=other)), referee)
    assert verdict["status"] == "unsure" and verdict["decided_by"]["single_answer"] == "unsure"
    assert verdict["scores"]["single_answer"] is None
    assert verdict["reasons"][0]["reason"].startswith("unsure: the quote is in no passage")


def test_an_adjudicator_without_usable_json_leaves_the_dispute_unsure():
    referee = Judge("no idea", "still no idea")
    verdict = run(Judge(clean()), Judge(clean(clear={"label": "no"})), referee)
    assert verdict["status"] == "unsure" and verdict["labels"]["adjudicator"]["error"]
    other = {"label": "no", "quote": "returned within 30 days", "passage": 2}
    verdict = run(Judge(clean()), Judge(clean(single_answer=other)), Judge("no idea"))
    assert verdict["status"] == "unsure" and verdict["labels"]["adjudicator"]["error"]


def test_a_label_one_judge_did_not_give_is_a_dispute():
    reply = clean()
    del reply["clear"]
    referee = Judge({"label": "yes", "reason": "ok"})
    verdict = run(Judge(reply, reply), Judge(clean()), referee)
    assert verdict["decided_by"]["clear_question"] == "adjudicator"


def test_judges_agree_on_the_outcome_even_with_different_scores():
    one = [{"fact": "box", "quote": "returned within 20 days"}]
    two = one + [{"fact": "desk", "quote": "reported to the help desk"}]
    referee = Judge({"decisions": []})
    verdict = run(Judge(clean(missing_key_facts=one)), Judge(clean(missing_key_facts=two)),
                  referee)
    assert verdict["decided_by"]["completeness"] == "judges" and referee.sent == []
    assert verdict["scores"]["completeness"] == round((0.5 + 0.333) / 2, 3)


def test_a_check_neither_judge_labelled_goes_to_the_adjudicator():
    reply = clean()
    del reply["clear"]
    referee = Judge({"label": "no", "reason": "vague"})
    verdict = run(Judge(reply, reply), Judge(reply, reply), referee)
    assert verdict["decided_by"]["clear_question"] == "adjudicator"
    assert verdict["scores"]["clear_question"] == 0.0


def test_a_wrong_number_is_fixed_by_code_whatever_the_judges_say():
    item = record(expected_answer="Laptops go back within 25 days.", required_facts=["25 days"])
    verdict = run(Judge(clean()), Judge(clean()), item=item)
    assert verdict["status"] == "fix" and verdict["decided_by"]["correctness"] == "code"
    assert verdict["reasons"][0]["reason"].startswith("numbers not in the evidence: 25 days")


def test_the_same_record_and_replies_give_the_same_verdict():
    assert run(Judge(clean()), Judge(clean())) == run(Judge(clean()), Judge(clean()))


def test_one_judge_alone_is_refused():
    with pytest.raises(ValueError, match="one judge alone is not a review"):
        judge_record(record(), DOCS, index(), {"judge": Judge(clean()).llm})


def test_an_adjudicated_reason_says_what_is_wrong_before_any_quote():
    item = record()
    code = code_checks(item, DOCS)
    labels = {"single_answer": {"label": "no", "quote": "returned within 30 days"}}
    said = {"outcome": "fail", "quote": "returned within 30 days",
            "reason": "two passages disagree"}
    assert reason_of("single_answer", item, code, labels, said) == \
        "single_answer: no: returned within 30 days; the adjudicator: two passages disagree"
    assert reason_of("single_answer", item, code, {}, said) == \
        "the adjudicator: two passages disagree"
