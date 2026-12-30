"""Tests for a judge's labels: asked once, then every label and quote checked by code."""

import json

from judge_fakes import Judge, good_reply, record, view_of

from rag_titan.evaluation.judge.labels import ask_labels, check_labels, quoted
from rag_titan.evaluation.judge.prompts import JUDGE


def labels_of(reply, item=None):
    return check_labels(reply, view_of(item or record()))


def whys(dropped):
    return {entry["what"]: entry["why"] for entry in dropped}


def test_a_good_reply_keeps_every_label():
    labels, dropped = labels_of(good_reply())
    assert dropped == []
    assert labels["claims"] == {1: {"label": "supported", "quote": "returned within 20 days"},
                                2: {"label": "not_in_evidence", "quote": ""}}
    assert labels["facts"][1]["label"] == "in_evidence" and labels["missing_key_facts"] == []
    assert labels["single_answer"] == {"label": "no", "reason": "", "passage": "old.md@0-399",
                                       "quote": "returned within 30 days"}
    assert "answerable" not in labels          # code passed it: the judge was not asked


def test_an_invented_quote_is_dropped_and_logged():
    reply = good_reply()
    reply["claims"][0]["quote"] = "returned within 25 days"
    labels, dropped = labels_of(reply)
    assert 1 not in labels["claims"] and 2 in labels["claims"]
    assert whys(dropped) == {"claims 1": "the quote is not in the evidence passages"}


def test_a_quote_from_another_passage_does_not_prove_a_claim():
    reply = good_reply()
    reply["claims"][0]["quote"] = "returned within 30 days"       # old.md, not the evidence
    assert "claims 1" in whys(labels_of(reply)[1])


def test_a_passage_quote_is_found_by_its_words_when_the_number_is_wrong():
    reply = good_reply()
    reply["single_answer"]["passage"] = 3                  # the quote is only in passage 2
    assert labels_of(reply)[0]["single_answer"]["passage"] == "old.md@0-399"
    reply["single_answer"]["quote"] = "returned within 99 days"
    labels, dropped = labels_of(reply)
    assert "single_answer" not in labels and "single_answer" in whys(dropped)
    reply["single_answer"] = {"label": "no", "quote": "Every laptop must be returned within",
                              "passage": 3}                # in passages 1 and 2: which one?
    assert "single_answer" not in labels_of(reply)[0]


def test_unknown_labels_and_numbers_are_dropped():
    reply = good_reply()
    reply["claims"] = [{"n": 1, "label": "mostly true", "quote": "returned within 20 days"},
                       {"n": 7, "label": "supported", "quote": "returned within 20 days"},
                       {"n": 2, "label": "Not in evidence"}, {"n": 2, "label": "supported"}]
    reply["evidence_proves"] = {"label": "maybe"}
    labels, dropped = labels_of(reply)
    assert labels["claims"] == {2: {"label": "not_in_evidence", "quote": ""}}
    assert whys(dropped) == {"claims 1": "unknown label 'mostly true'",
                             "claims 7": "no claim has this number",
                             "claims 2": "labelled twice: the first label is kept",
                             "evidence_proves": "unknown label 'maybe'"}


def test_unnumbered_items_are_numbered_by_place_only_when_they_match_exactly():
    reply = good_reply()
    reply["claims"] = [{"label": "supported", "quote": "returned within 20 days"},
                       {"label": "not_in_evidence"}]
    assert labels_of(reply)[0]["claims"] == {
        1: {"label": "supported", "quote": "returned within 20 days"},
        2: {"label": "not_in_evidence", "quote": ""}}
    reply["claims"] = reply["claims"][:1]                       # one label for two claims
    assert labels_of(reply)[0]["claims"] == {}
    reply["claims"] = [{"label": "supported", "quote": "returned within 20 days"},
                       {"n": 2, "label": "not_in_evidence"}]   # numbered in part: no guess
    assert labels_of(reply)[0]["claims"] == {2: {"label": "not_in_evidence", "quote": ""}}


def test_a_missing_key_or_wrong_shape_is_logged_not_guessed():
    reply = good_reply()
    reply["facts"] = "all good"
    reply["missing_key_facts"] = [{"fact": "box size", "quote": "a box of 40 cm"}, "x"]
    labels, dropped = labels_of(reply)
    assert labels["facts"] == {} and labels["missing_key_facts"] == []
    assert whys(dropped) == {"facts": "not a list",
                             "missing_key_facts 1": "the quote is not in the evidence passages",
                             "missing_key_facts 2": "no fact"}


def test_keys_that_were_not_asked_are_ignored():
    reply = {**good_reply(), "score": 10}
    labels, _ = labels_of(reply)
    assert "score" not in labels and "answerable" not in labels


def test_a_quote_needs_two_words_and_ignores_case_and_punctuation():
    assert quoted("Returned, within 20 DAYS!", "Every laptop must be returned within 20 days.")
    assert not quoted("days", "within 20 days") and not quoted(None, "text")
    assert not quoted("within 20", "within 200 days")


def test_ask_labels_sends_the_prompt_and_the_view():
    judge = Judge(good_reply())
    result = ask_labels(judge.llm, view_of(record()))
    system, user = judge.sent[0][0]["content"], judge.sent[0][-1]["content"]
    assert system == JUDGE["text"] and user.startswith("QUESTION: How long")
    assert result["prompt"] == "judge-3" and result["error"] is None
    assert '"clear"' not in user                 # asked apart, without the passages
    assert result["labels"]["claims"][1]["label"] == "supported"


def test_a_reply_wrapped_in_thinking_and_fences_still_works():
    judge = Judge("<think>hmm</think>Here:\n```json\n" + json.dumps(good_reply()) + "\n```")
    assert ask_labels(judge.llm, view_of(record()))["dropped"] == []


def test_keys_the_judge_left_out_are_asked_once_more_alone():
    first = {key: value for key, value in good_reply().items() if key != "evidence_proves"}
    judge = Judge(first, {"evidence_proves": {"label": "yes", "reason": "plain"}})
    result = ask_labels(judge.llm, view_of(record()))
    assert result["calls"] == 2 and result["labels"]["evidence_proves"]["label"] == "yes"
    assert result["labels"]["claims"][1]["label"] == "supported"
    second = judge.sent[1][-1]["content"].split("from a passage.\n")[1].split("\nLabels:")[0]
    assert json.loads(second) == {"evidence_proves": {"label": "", "reason": ""}}


def test_a_key_still_missing_after_the_second_call_is_logged():
    first = {key: value for key, value in good_reply().items() if key != "evidence_proves"}
    result = ask_labels(Judge(first, {"other": 1}).llm, view_of(record()))
    assert {"what": "evidence_proves", "why": "the judge gave no label"} in result["dropped"]
    assert result["calls"] == 2 and "claims" in result["labels"]


def test_a_reply_without_json_is_retried_once_then_gives_no_labels():
    judge = Judge("I think it is fine.", "Still no JSON.")
    result = ask_labels(judge.llm, view_of(record()))
    assert len(judge.sent) == 2 and result["labels"] == {}
    assert "No usable JSON" in result["error"]


def test_nothing_to_ask_makes_no_call():
    judge = Judge(good_reply())
    view = view_of(record())
    result = ask_labels(judge.llm, {**view, "keys": []})
    assert judge.sent == [] and result["labels"] == {}
