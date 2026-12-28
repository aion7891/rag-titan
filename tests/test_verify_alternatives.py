"""Tests for check 4: other passages that answer the question too, and conflicts."""

import json
import re

from rag_titan.evaluation import check_golden
from rag_titan.evaluation.generate.passages import split_passages
from rag_titan.evaluation.verify import PassageIndex, verify_question
from rag_titan.evaluation.verify.alternatives import find_alternatives
from rag_titan.evaluation.verify.prompts import (
    ALTERNATIVES,
    ALTERNATIVES_JSON,
    CANNOT,
    CLOSED_BOOK,
    ROUND_TRIP,
)
from rag_titan.llm import FunctionLLM

DOCUMENTS = {
    "hr.md": "The daily meal allowance is 40 euros for every traveller on a business trip.",
    "travel.md": "On a business trip every traveller gets a daily meal allowance of 40 euros.",
    "old.md": "Old rule for a business trip: the daily meal allowance is 35 euros.",
    "hotel.md": "Hotels on a business trip must cost under 150 euros. Book them early.",
}
INDEX = PassageIndex([p for name, text in DOCUMENTS.items() for p in split_passages(name, text)])
QUOTE = "The daily meal allowance is 40 euros"
RECORD = {"id": "g-1", "question": "How much is the daily meal allowance on a business trip?",
          "expected_answer": "The daily meal allowance is 40 euros.",
          "required_facts": ["40 euros"], "answerable": True, "task_type": "numeric",
          "expected_evidence": [{"doc_id": "hr.md", "start": 0, "end": len(QUOTE),
                                 "quote": QUOTE}],
          "validated": False, "provenance": {}}


def listed(user):
    """{passage text: its number} of the passages shown to the verifier."""
    return {text.strip(): int(n) for n, text in re.findall(r"\[(\d+)\] (.*?)(?=\n\n|\Z)", user,
                                                             re.S)}


def judge_all(user):
    """A good judge: allowance passages answer (quoting them), the hotel one is related."""
    shown = listed(user)
    assert DOCUMENTS["hr.md"] not in shown                # the question's own passage is not asked
    answers = [{"passage": n, "quote": text.split(": ")[-1].rstrip(".")}
               for text, n in shown.items() if "allowance" in text]
    return {"answers": answers, "related": [n for t, n in shown.items() if "Hotels" in t]}


def checker(judge=judge_all, calls=None, convert=lambda user: "still no idea"):
    """A scripted verifier: the judge for check 4, the evidence's own number for the round trip."""
    def reply(messages):
        system, user = messages[0]["content"], messages[-1]["content"]
        if calls is not None:
            calls.append(system)
        if system in (ALTERNATIVES["text"], ALTERNATIVES_JSON["text"]):
            answer = (judge if system == ALTERNATIVES["text"] else convert)(user)
            return answer if isinstance(answer, str) else json.dumps(answer)
        if system == ROUND_TRIP["text"]:
            found = re.search(r"allowance (?:is|of) (\d+) euros", user.split("Evidence:")[1])
            return f"The daily meal allowance is {found.group(1)} euros." if found else CANNOT
        assert system == CLOSED_BOOK["text"]
        return "I DO NOT KNOW"
    return FunctionLLM(reply, model="checker")


def without(name):
    """The index without one document, to test one kind of passage at a time."""
    return PassageIndex([p for p in INDEX.passages if p["doc_id"] != name])


def test_an_agreeing_copy_becomes_alternative_evidence_with_an_exact_quote():
    result = verify_question(RECORD, checker(), without("old.md"), same_model=False)
    record = result["record"]
    [alternative] = record["alternative_evidence"]
    assert alternative["doc_id"] == "travel.md"
    assert DOCUMENTS["travel.md"][alternative["start"]:alternative["end"]] == alternative["quote"]
    assert [item["doc_id"] for item in record["related_evidence"]] == ["hotel.md"]
    assert result["decision"] == "accept" and result["factors"]["alternatives"] == 0.95
    assert "conflicting_evidence" not in record and result["note"] is None
    assert check_golden([record], DOCUMENTS)["problems"] == []


def test_a_copy_with_a_different_answer_is_a_conflict_that_waits_for_review():
    for same_model in (False, True):                     # 0.4 or 0.36: review, never dropped
        result = verify_question(RECORD, checker(), INDEX, same_model=same_model)
        assert result["decision"] == "review" and "conflict" in result["tags"]
        assert result["confidence"] < 0.6
        [conflict] = result["record"]["conflicting_evidence"]
        assert conflict["doc_id"] == "old.md" and "35 euros" in conflict["answer"]
        assert result["note"].startswith("conflict: old.md@")


def test_a_made_up_quote_is_ignored_not_trusted():
    def inventor(user):
        number = listed(user)[DOCUMENTS["travel.md"]]
        return {"answers": [{"passage": number, "quote": "allowance is 40 euros a day for all"}]}
    found = find_alternatives(checker(inventor), RECORD, without("old.md"))
    assert found["alternative_evidence"] == [] and found["unverified"] == 1
    assert verify_question(RECORD, checker(inventor), without("old.md"), False)["confidence"] == 1


def test_a_passage_that_cannot_answer_alone_is_only_related():
    def hotel_answers(user):
        number = listed(user)[DOCUMENTS["hotel.md"]]
        return {"answers": [{"passage": str(number), "quote": "must cost under 150 euros"}],
                "related": [True, 99, "x"]}                 # unusable numbers are ignored
    found = find_alternatives(checker(hotel_answers), RECORD, without("old.md"))
    assert found["alternative_evidence"] == [] and found["conflicts"] == []
    assert found["related_evidence"] == [{"doc_id": "hotel.md", "start": 0,
                                          "end": len(DOCUMENTS["hotel.md"])}]


def test_an_unreadable_reply_sends_the_question_to_review_saying_check_4_was_not_done():
    calls = []
    result = verify_question(RECORD, checker(lambda user: "no idea", calls), INDEX, False)
    assert result["decision"] == "review" and "alternatives_unchecked" in result["tags"]
    assert result["confidence"] == 1 and result["note"].startswith("other passages not checked")
    assert "alternatives" not in result["record"]["validation"]["checks"]
    assert result["alternatives"]["checked"] is False
    assert calls.count(ALTERNATIVES["text"]) == 1 and calls.count(ALTERNATIVES_JSON["text"]) == 2


def test_no_other_passage_on_the_topic_costs_no_call():
    calls = []
    alone = PassageIndex(split_passages("hr.md", DOCUMENTS["hr.md"]))
    found = find_alternatives(checker(calls=calls), RECORD, alone)
    assert calls == [] and found["checked"] is True and found["alternative_evidence"] == []


def test_top_k_limits_the_passages_judged():
    shown = []

    def counting(user):
        shown.append(len(listed(user)))
        return {"answers": [], "related": []}
    find_alternatives(checker(counting), RECORD, INDEX, top_k=1)
    find_alternatives(checker(counting), RECORD, INDEX)
    assert shown == [1, 3]                                 # the 3 passages that are not gold


def test_top_k_holds_when_the_question_s_own_passage_ranks_low():
    shown = []

    def counting(user):
        shown.append(len(listed(user)))
        return {"answers": [], "related": []}
    gold = {"id": "z.md@0-30", "doc_id": "z.md", "start": 0, "end": 30, "text": "x" * 30}
    record = {**RECORD, "expected_evidence": [{"doc_id": "z.md", "start": 0, "end": 30}]}
    find_alternatives(checker(counting), record, PassageIndex([*INDEX.passages, gold]), top_k=1)
    assert shown == [1]


def test_a_passage_both_answering_and_related_counts_once_as_an_answer():
    def both(user):
        number = listed(user)[DOCUMENTS["travel.md"]]
        return {"answers": [{"passage": number, "quote": "a daily meal allowance of 40 euros"}],
                "related": [number]}
    found = find_alternatives(checker(both), RECORD, without("old.md"))
    assert [item["doc_id"] for item in found["alternative_evidence"]] == ["travel.md"]
    assert found["related_evidence"] == []
