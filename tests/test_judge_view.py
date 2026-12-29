"""Tests for what a judge sees of a golden record (judge_view, render_view)."""

import json

from judge_fakes import ANSWER, QUOTE, record, view_of

from rag_titan.evaluation.brief import load_brief
from rag_titan.evaluation.judge.prompts import JUDGE, VERSIONS
from rag_titan.evaluation.judge.view import UNANSWERABLE_PASSAGES, render_view


def test_the_view_holds_the_numbered_claims_facts_and_quotes():
    view = view_of(record())
    assert view["claims"] == ["Every laptop must be returned within 20 days",
                              "Ask the help desk for a box"]
    assert view["facts"] == ["20 days"] and view["quotes"] == [QUOTE]
    text = render_view(view)
    assert f"EXPECTED ANSWER: {ANSWER}" in text
    assert "1. Every laptop must be returned within 20 days\n2. Ask the help desk" in text
    assert "REQUIRED FACTS:\n1. 20 days" in text and f'- "{QUOTE}"' in text


def test_the_evidence_passage_comes_first_and_is_marked():
    passages = view_of(record())["passages"]
    assert passages[0]["evidence"] and passages[0]["id"].startswith("it.md")
    assert [p["n"] for p in passages] == list(range(1, len(passages) + 1))
    assert not any(p["evidence"] for p in passages[1:])
    assert "[1] (evidence) # Equipment" in render_view(view_of(record()))


def test_only_the_keys_of_the_open_checks_are_asked():
    view = view_of(record())
    assert view["keys"] == ["claims", "answers_question", "facts", "missing_key_facts",
                            "evidence_proves", "single_answer", "clear"]
    text = render_view(view)
    filled = json.loads(text.split("from a passage.\n")[1].split("\nLabels:")[0])
    assert list(filled) == view["keys"]
    assert filled["claims"] == [{"n": 1, "label": "", "quote": ""},
                                {"n": 2, "label": "", "quote": ""}]
    assert filled["single_answer"] == {"label": "", "quote": "", "passage": 0}
    assert filled["clear"] == {"label": "", "reason": ""}
    assert text.endswith("clear: yes or no")             # the template comes last
    assert "claims: supported or contradicted or not_in_evidence" in text


def test_a_check_code_failed_is_not_asked_again():
    view = view_of(record(question="What does the passage say?"))
    assert "clear_question" not in view["open"] and "clear" not in view["keys"]


def test_an_unanswerable_record_shows_no_answer_and_more_passages():
    view = view_of({"id": "u-1", "question": "What is the weekly parking allowance for staff?",
                    "answerable": False, "expected_answer": "There is none."})
    assert view["claims"] == [] and view["facts"] == [] and view["answer"] == ""
    assert view["keys"] == ["answerable", "clear"]
    assert 0 < len(view["passages"]) <= UNANSWERABLE_PASSAGES
    assert not any(p["evidence"] for p in view["passages"])
    assert "EXPECTED ANSWER: none" in render_view(view)


def test_the_brief_is_shown_only_when_its_check_is_open():
    brief = load_brief("Who asks: new employees. Skip: Appendix")
    view = view_of(record(), brief)
    assert view["brief"] == ["- Who asks: new employees."] and "brief" in view["keys"]
    assert "BRIEF (what the user wants to test):\n- Who asks" in render_view(view)
    assert "they do not rule out other topics" in render_view(view)    # Risks is no whitelist
    assert view_of(record(), load_brief("Skip: Appendix"))["brief"] == []
    skipped = view_of(record(), load_brief("Who asks: new employees. Skip: Equipment"))
    assert skipped["brief"] == [] and "brief" not in skipped["keys"]    # failed by code
    assert view_of(record())["brief"] == []


def test_only_notes_that_say_something_reach_the_judge():
    assert view_of(record())["notes"] == []
    answer = "Every laptop must be returned within 20 days after the last working day."
    view = view_of(record(expected_answer=answer, required_facts=["last working day"]))
    assert view["notes"] == ["completeness: numbers of the answer in no required fact: 20 days"]


def test_the_same_record_always_gives_the_same_message():
    assert render_view(view_of(record())) == render_view(view_of(record()))


def test_the_prompt_asks_for_quotes_and_never_for_a_score():
    assert JUDGE["version"] == VERSIONS["judge"] == "judge-2"
    assert "exact words" in JUDGE["text"] and "Never use what you know" in JUDGE["text"]
    assert "score" not in JUDGE["text"].lower()
