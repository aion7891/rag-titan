"""Tests for type confirmation, difficulty, the passage index and unanswerable questions."""

import json

import pytest

from rag_titan.evaluation.generate.classify import confirm_type, numbers_in_evidence
from rag_titan.evaluation.generate.difficulty import difficulty, distractors, lexical_gap
from rag_titan.evaluation.generate.unanswerable import (
    near_miss,
    unanswerable_decision,
    unanswerable_record,
    verify_unanswerable,
)
from rag_titan.evaluation.runtime import ModelReplyError, strip_thinking
from rag_titan.evaluation.verify import PassageIndex
from rag_titan.evaluation.verify.prompts import ANSWERS, ANSWERS_REMINDER, CLOSED_BOOK, NEAR_MISS
from rag_titan.llm import FunctionLLM


def passage(name, text, start=0):
    return {"id": f"{name}@{start}", "doc_id": name, "start": start, "end": start + len(text),
            "text": text}


@pytest.mark.parametrize("answer, facts, kind", [
    ("It is 40 euros.", ["40 euros"], "numeric"),
    ("First open the portal, then choose a hotel.", ["portal"], "procedural"),
    ("Twice, unless another member has reserved it.", ["Twice"], "conditional"),
    ("Book hotels through the company portal.", ["company portal"], "fact"),
    ("Taskon V6 scanners are built in Ostrava.", ["Taskon V6", "Ostrava"], "fact"),
    ("Hold the button for 15 seconds, then unplug it.", ["15 seconds"], "procedural"),
    ("It weighs 2.5 kg.", ["2.5 kg"], "numeric"),
    ("If it is returned within 45 days, the buyer gets the full price.", ["45 days"],
     "conditional"),
    ("Request it in the HR portal two weeks before the first day off.", ["HR portal"], "fact"),
    ("Five days can be carried over to the next year.", ["Five days"], "fact"),
    ("Open the portal. Next, choose a hotel.", ["portal"], "procedural"),
])
def test_the_type_comes_from_the_record(answer, facts, kind):
    assert confirm_type({"expected_answer": answer, "required_facts": facts,
                         "expected_evidence": [{}]}) == kind


def test_unanswerable_and_multi_span_records_keep_their_kind():
    assert confirm_type({"answerable": False}) == "unanswerable"
    assert confirm_type({"task_type": "comparison", "expected_evidence": [{}, {}]}) == "comparison"


def test_numbers_of_a_numeric_answer_must_be_in_the_quotes():
    record = {"expected_answer": "40 euros a day", "expected_evidence": [{"quote": "40 euros."}]}
    assert numbers_in_evidence(record)
    assert not numbers_in_evidence(dict(record, expected_answer="45 euros a day"))


def test_lexical_gap_of_the_designs_worked_example():
    quote = ["Flights above 500 euros need manager approval 14 days before travel."]
    same = "How many days before travel do flights above 500 euros need manager approval?"
    assert lexical_gap(same, quote) == 0.0
    assert lexical_gap("How early must I get sign-off for an expensive plane ticket?",
                       quote) == 1.0


def test_distractors_count_look_alike_passages():
    texts = ["meal allowance 40 euros", "meal allowance rules", "meal allowance for staff",
             "hotel booking portal"]
    index = PassageIndex([passage(f"d{n}.md", text) for n, text in enumerate(texts)])
    assert distractors("meal allowance", {0}, index) == 2
    assert distractors("hotel portal", {3}, index) == 0
    assert distractors("unrelated words", {0}, index) == 10       # no word of its evidence


def test_difficulty_score_and_level():
    index = PassageIndex([passage("t.md", "The daily meal allowance is 40 euros.")])
    record = {"question": "How much is the daily meal allowance?", "task_type": "numeric",
              "expected_evidence": [{"doc_id": "t.md", "start": 0, "end": 37,
                                     "quote": "The daily meal allowance is 40 euros."}]}
    measured = difficulty(record, index)
    assert measured["difficulty"] == "easy" and measured["difficulty_score"] == 0.0
    hard = dict(record, question="What do I get for food when I travel?", task_type="conditional")
    assert difficulty(hard, index)["difficulty_score"] > measured["difficulty_score"]


def test_the_index_finds_gold_passages_by_overlap():
    index = PassageIndex([passage("a.md", "x" * 50), passage("a.md", "y" * 50, start=50),
                          passage("b.md", "z" * 50), passage("a.md", "w" * 50, start=100)])
    assert index.gold({"expected_evidence": [{"doc_id": "a.md", "start": 40, "end": 60}]}) == {0, 1}
    with pytest.raises(ValueError):
        PassageIndex([])


def test_strip_thinking_removes_think_blocks():
    assert strip_thinking("<think>hmm</think>\n 40 euros. ") == "40 euros."


# ---- unanswerable ----

RECORD = {"id": "g-1", "question": "How much is the daily meal allowance on business trips?",
          "expected_evidence": [{"quote": "The daily meal allowance is 40 euros."}]}


def scripted(near=None, answers=(), knows=False):
    def reply(messages):
        system = messages[0]["content"]
        if system == NEAR_MISS["text"]:
            return json.dumps({"question": near})
        if system == ANSWERS["text"]:
            assert messages[-1]["content"].endswith(ANSWERS_REMINDER)
            return json.dumps({"answers": answers if isinstance(answers, str) else list(answers)})
        assert system == CLOSED_BOOK["text"]
        return "It is probably 30 euros." if knows else "I DO NOT KNOW"
    return FunctionLLM(reply, model="m")


def test_a_near_miss_is_a_changed_question_that_passes_the_checks():
    question, problems = near_miss(scripted("How much is the daily laundry allowance on trips?"),
                                   RECORD)
    assert problems == [] and "laundry" in question
    same, problems = near_miss(scripted(RECORD["question"].upper()), RECORD)
    assert "the question was not changed" in problems
    code = dict(RECORD, question="Who designed the Glaston V2 router for the company?")
    changed, problems = near_miss(scripted("Who designed the Glaston V1 router for the company?"),
                                  code)
    assert problems == []                                     # one changed code is a near miss


def test_an_unanswerable_question_is_checked_against_the_best_passages():
    index = PassageIndex([passage("t.md", "The daily meal allowance is 40 euros."),
                          passage("l.md", "Laundry is paid up to 10 euros a day.")])
    question = "How much is the daily laundry allowance?"
    first = index.search(question)[0][0]["id"]               # passages are numbered best first
    answered = verify_unanswerable(scripted(answers=[1]), question, index)
    assert answered["answered_by"] == [first]
    assert unanswerable_decision(answered, False)[2].startswith("a passage answers it")

    as_text = verify_unanswerable(scripted(answers=["1"]), question, index)
    assert as_text["answered_by"] == [first]                 # "1" is still passage 1
    with pytest.raises(ModelReplyError, match="must be a list"):
        verify_unanswerable(scripted(answers="none"), question, index)

    clean = verify_unanswerable(scripted(answers=[99, True]), question, index)
    assert clean["answered_by"] == [] and clean["declined"]
    assert unanswerable_decision(clean, False) == ("accept", 1.0, None)
    assert unanswerable_decision(clean, True) == ("accept", 0.9, None)

    known = verify_unanswerable(scripted(knows=True), question, index)
    assert unanswerable_decision(known, False) == ("drop", 0.0, "answered without the documents")


def test_an_unanswerable_record_has_no_answer_and_points_to_its_source():
    made = unanswerable_record("g-9", "How much is the laundry allowance?", RECORD, {"m": "x"})
    assert made["answerable"] is False and "expected_answer" not in made
    assert made["provenance"] == {"m": "x", "variant_of": "g-1"}
    from rag_titan.evaluation import check_golden
    assert check_golden([made])["problems"] == []
