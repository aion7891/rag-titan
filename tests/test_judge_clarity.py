"""Tests for clear_question: asked apart, with the question only, never the passages."""

from judge_fakes import DOCS, QUOTE, Judge, index, record, view_of

from rag_titan.evaluation.judge.clarity import add_clarity, clarity_message, settle_clarity
from rag_titan.evaluation.judge.labels import ask_labels
from rag_titan.evaluation.judge.panel import judge_record
from rag_titan.evaluation.judge.prompts import CLARITY, VERSIONS


def clean(clear):
    """A reply that passes every other open check of record(expected_answer=QUOTE)."""
    return {"claims": [{"n": 1, "label": "supported", "quote": "returned within 20 days"}],
            "answers_question": {"label": "yes", "reason": "it gives the time"},
            "facts": [{"n": 1, "label": "in_evidence", "quote": "within 20 days"}],
            "missing_key_facts": [], "evidence_proves": {"label": "yes", "reason": "it does"},
            "single_answer": {"label": "yes", "quote": "", "passage": 0}, "clear": clear}


def judged(a, b, referee=None, item=None):
    models = {"judge": a.llm, "reviewer": b.llm, "adjudicator": (referee or a).llm}
    return judge_record(item or record(expected_answer=QUOTE), DOCS, index(), models)


def test_a_judge_sees_the_question_and_nothing_else():
    judge = Judge(clean({"label": "yes", "reason": "it names the laptop"}))
    view = view_of(record())
    result = add_clarity(judge.llm, view, ask_labels(judge.llm, view))
    system, message = judge.asked_clear[0][0]["content"], judge.asked_clear[0][-1]["content"]
    assert system == CLARITY["text"] and message == clarity_message(view["question"])
    assert "within 20 days" not in message and "PASSAGES" not in message     # no documents
    assert "EXPECTED ANSWER" not in message
    assert result["labels"]["clear"] == {"label": "yes", "reason": "it names the laptop"}
    assert result["calls"] == 2


def test_the_prompt_says_a_company_question_is_clear_when_it_names_its_subject():
    assert "Do not judge whether you know the answer" in CLARITY["text"]
    assert "only the documents give" in CLARITY["text"]
    assert "the company never needs to be named" in CLARITY["text"]       # not "which one?"
    assert VERSIONS["clarity"] == CLARITY["version"] == "clarity-2"


def test_a_question_code_settled_is_not_asked():
    judge = Judge(clean({"label": "no", "reason": "vague"}))
    view = view_of(record(question="laptop return days", style="keyword"))   # n/a by code
    result = add_clarity(judge.llm, view, {"labels": {}, "dropped": [], "calls": 0})
    assert judge.asked_clear == [] and "clear" not in result["labels"]


def test_an_unusable_reply_gives_no_label_and_is_logged():
    judge = Judge("no json here")
    view = view_of(record())
    result = add_clarity(judge.llm, view, {"labels": {}, "dropped": [], "calls": 0})
    assert "clear" not in result["labels"] and result["dropped"][0]["what"] == "clear"
    result = add_clarity(Judge({"label": "maybe"}).llm, view,
                         {"labels": {}, "dropped": [], "calls": 0})
    assert "clear" not in result["labels"]
    assert result["dropped"] == [{"what": "clear", "why": "unknown label 'maybe'"}]


def test_both_judges_saying_no_make_it_fix_without_the_adjudicator():
    no = clean({"label": "no", "reason": "it never names the device"})
    referee = Judge({"label": "yes", "reason": "unused"})
    verdict = judged(Judge(no), Judge(no), referee)
    assert verdict["status"] == "fix" and verdict["decided_by"]["clear_question"] == "judges"
    assert referee.asked_clear == [] and verdict["reasons"][0]["check"] == "clear_question"


def test_a_dispute_shows_the_adjudicator_both_reasons_but_no_passages():
    referee = Judge({"label": "no", "reason": "which laptop?"})
    verdict = judged(Judge(clean({"label": "yes", "reason": "A-REASON"})),
                     Judge(clean({"label": "no", "reason": "B-REASON"})), referee)
    message = referee.asked_clear[0][-1]["content"]
    assert "A-REASON" in message and "B-REASON" in message and "within 20 days" not in message
    assert "yes or no or unsure" in message
    assert verdict["decided_by"]["clear_question"] == "adjudicator"
    assert verdict["scores"]["clear_question"] == 0.0 and verdict["status"] == "fix"
    assert "which laptop?" in verdict["reasons"][0]["reason"]


def test_an_unsure_or_unknown_decision_is_unsure_never_a_pass():
    for reply in ({"label": "unsure", "reason": "cannot tell"}, {"label": "perhaps"}):
        verdict = judged(Judge(clean({"label": "yes", "reason": "ok"})),
                         Judge(clean({"label": "no", "reason": "vague"})), Judge(reply))
        assert verdict["status"] == "unsure"
        assert verdict["decided_by"]["clear_question"] == "unsure"


def test_settle_clarity_keeps_the_other_decisions():
    view = view_of(record())
    referee = {"decisions": {"single_answer": {"outcome": "pass"}}, "calls": 1, "error": None,
               "dropped": [], "prompt": "adjudicate-5"}
    adjudicator = Judge({"label": "yes", "reason": "plain"})
    settled = settle_clarity(adjudicator.llm, view,
                             {"clear": {"label": "yes", "reason": "ok"}}, {}, referee)
    assert settled["decisions"]["single_answer"] == {"outcome": "pass"}
    assert settled["decisions"]["clear_question"]["outcome"] == "pass"
    assert settled["calls"] == 2 and settled["error"] is None
    assert "CHECKER B SAID: no usable label" in adjudicator.asked_clear[0][-1]["content"]


def test_every_verdict_names_the_clarity_prompt():
    verdict = judged(Judge(clean({"label": "yes", "reason": "ok"})),
                     Judge(clean({"label": "yes", "reason": "ok"})))
    assert verdict["prompts"]["clarity"] == "clarity-2" and verdict["status"] == "pass"
