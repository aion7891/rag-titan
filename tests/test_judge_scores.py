"""Tests for the scores code computes from a judge's labels (scores.py)."""

from judge_fakes import DOCS, QUOTE, record

from rag_titan.evaluation.judge import code_checks
from rag_titan.evaluation.judge.scores import (
    check_scores,
    claim_labels,
    outcome_of,
    record_score,
)


def labels(**changes):
    base = {"claims": {1: {"label": "supported", "quote": "q"},
                       2: {"label": "supported", "quote": "q"}},
            "answers_question": {"label": "yes", "reason": ""},
            "facts": {1: {"label": "in_evidence", "quote": "q"}}, "missing_key_facts": [],
            "evidence_proves": {"label": "yes", "reason": ""},
            "single_answer": {"label": "yes", "reason": ""},
            "clear": {"label": "yes", "reason": ""}, "brief": {"label": "fits", "reason": ""}}
    return {**base, **changes}


def scores(item=None, **changes):
    item = item or record()
    return check_scores(item, code_checks(item, DOCS), labels(**changes))


def test_good_labels_give_one_and_code_decided_checks_keep_code_outcome():
    found = scores()
    assert {name: found[name] for name in ("correctness", "completeness", "evidence_fit",
                                           "single_answer", "clear_question")} == {
        "correctness": 1.0, "completeness": 1.0, "evidence_fit": 1.0, "single_answer": 1.0,
        "clear_question": 1.0}
    assert found["answerable"] == 1.0 and found["fits_brief"] == 1.0       # code passed them
    wrong = record(expected_answer="Laptops go back within 25 days.")
    assert scores(wrong)["correctness"] == 0.0                              # code failed it


def test_a_contradicted_claim_or_an_answer_to_another_question_gives_zero():
    contradicted = {1: {"label": "supported", "quote": "q"},       # claim 1 is copied by code
                    2: {"label": "contradicted", "quote": "q"}}
    assert scores(claims=contradicted)["correctness"] == 0.0
    assert scores(answers_question={"label": "no"})["correctness"] == 0.0
    assert scores(answers_question={"label": "partly"})["correctness"] == 0.5


def test_faithfulness_is_the_share_of_supported_claims():
    half = {1: {"label": "supported", "quote": "q"}, 2: {"label": "not_in_evidence"}}
    assert scores(claims=half)["faithfulness"] == 0.5


def test_code_labels_of_claims_win_over_the_judge():
    item = record(expected_answer=QUOTE + " Ask the help desk for a box.")
    code = code_checks(item, DOCS)
    said = {1: {"label": "not_in_evidence"}, 2: {"label": "supported", "quote": "q"}}
    assert claim_labels(code, {"claims": said}) == {1: "supported", 2: "supported"}
    wrong = record(expected_answer="Laptops go back within 25 days. Ask for a box today.")
    code = code_checks(wrong, DOCS)
    assert claim_labels(code, {"claims": {1: {"label": "supported"}}})[1] == "contradicted"


def test_a_missing_label_gives_no_score():
    assert scores(answers_question=None)["correctness"] is None
    assert scores(claims={1: {"label": "supported", "quote": "q"}})["faithfulness"] is None
    assert scores(claims={1: {"label": "supported", "quote": "q"}})["correctness"] is None
    assert scores(missing_key_facts=None)["completeness"] is None
    assert scores(clear=None)["clear_question"] is None


def test_completeness_counts_the_missing_key_facts():
    missing = [{"fact": "the box", "quote": "q"}]
    assert scores(missing_key_facts=missing)["completeness"] == 0.5


def test_evidence_fit_is_capped_by_the_required_facts_in_it():
    assert scores(evidence_proves={"label": "partly"})["evidence_fit"] == 0.5
    assert scores(facts={1: {"label": "missing", "quote": ""}})["evidence_fit"] == 0.0


def test_answerable_is_right_when_the_judge_agrees_with_the_record():
    item = {"id": "u-1", "question": "What is the weekly parking allowance for staff?",
            "answerable": False}
    assert scores(item, answerable={"label": "no"})["answerable"] == 1.0
    assert scores(item, answerable={"label": "yes"})["answerable"] == 0.0
    assert scores(item)["correctness"] == "n/a"


def test_outcomes_and_the_record_score():
    assert [outcome_of(value) for value in (1.0, 0.5, None, "n/a")] == ["pass", "fail", None,
                                                                        "n/a"]
    assert record_score({"a": 1.0, "b": 0.5, "c": "n/a", "d": None}) == 0.75
    assert record_score({"a": "n/a"}) is None
