"""Tests for Step A (facts with checked quotes), the code checks and Step B (the writer)."""

import json
import random

import pytest

from rag_titan.evaluation import check_golden
from rag_titan.evaluation.generate import (
    build_record,
    extract_facts,
    pick_facts,
    question_problems,
    split_passages,
    write_question,
)
from rag_titan.evaluation.generate.prompts import FACTS, VERSIONS, WRITE
from rag_titan.evaluation.runtime import ModelReplyError
from rag_titan.llm import FunctionLLM

TEXT = ("Economy class is required for all flights under six hours.  Business class is allowed "
        "for flights of six hours or longer.\n\nThe daily meal allowance is 40 euros. Receipts "
        "are needed for every meal above 15 euros.")
PASSAGE = split_passages("travel.md", TEXT)[0]


def scripted(facts=None, writes=()):
    """A model: the facts prompt gets `facts`, the write prompt gets `writes` in order."""
    writes, prompts = list(writes), []

    def reply(messages):
        prompts.append(messages[-1]["content"])
        if messages[0]["content"] == FACTS["text"]:
            return json.dumps(facts)
        return json.dumps(writes.pop(0) if len(writes) > 1 else writes[0])
    return FunctionLLM(reply, model="scripted"), prompts


FACT_LIST = [
    {"statement": "Short flights are economy.", "quote": "Economy class is required for all "
     "flights under six hours.", "kind": "conditional"},
    {"statement": "Meals: 40 euros a day.", "quote": "The daily  meal allowance is 40 euros.",
     "kind": "numeric"},
    {"statement": "Made up.", "quote": "Hotels must cost less than 150 euros.", "kind": "fact"},
    {"statement": "Too short.", "quote": "40 euros", "kind": "numeric"},
    {"statement": "No kind given.", "quote": "Receipts are needed for every meal above 15 euros."},
]


def test_step_a_keeps_only_quotes_found_in_the_passage_with_exact_offsets():
    llm, _ = scripted(FACT_LIST)
    facts, dropped = extract_facts(llm, PASSAGE)
    assert dropped == 2                                       # made up, too short
    assert [fact["kind"] for fact in facts] == ["conditional", "numeric", "fact"]
    for fact in facts:
        assert TEXT[fact["start"]:fact["end"]] == fact["quote"]
    assert facts[1]["quote"] == "The daily meal allowance is 40 euros."   # the document's words


def test_step_a_drops_a_quote_given_twice_and_bad_items():
    twice = FACT_LIST[:1] * 2 + [{"statement": "", "quote": "Business class is allowed"},
                                 {"statement": "x", "quote": 7}]
    facts, dropped = extract_facts(scripted(twice)[0], PASSAGE)
    assert len(facts) == 1 and dropped == 2


def test_step_a_gives_up_when_the_model_never_returns_a_list():
    llm = FunctionLLM(lambda messages: "I found some facts!", model="x")
    with pytest.raises(ModelReplyError):
        extract_facts(llm, PASSAGE)


def facts():
    return extract_facts(scripted(FACT_LIST)[0], PASSAGE)[0]


def test_pick_facts_prefers_the_wanted_kind():
    rng = random.Random(0)
    assert pick_facts(facts(), "numeric", rng)[0]["kind"] == "numeric"
    assert pick_facts(facts(), "procedural", rng) == []
    assert len(pick_facts(facts(), "fact", rng)) == 1
    with pytest.raises(ValueError, match="Unknown question type"):
        pick_facts(facts(), "multi_hop", rng)


GOOD = {"question": "How much is the daily meal allowance on a business trip?",
        "expected_answer": "The daily meal allowance is 40 euros.",
        "required_facts": ["40 euros"]}
QUOTE = ["The daily meal allowance is 40 euros."]


def test_a_good_question_passes_every_check():
    assert question_problems(GOOD, QUOTE) == []


@pytest.mark.parametrize("change, words", [
    ({"question": "Allowance?"}, "the question has 1 words"),
    ({"question": "The daily meal allowance for business trips is something"}, 'end with "?"'),
    ({"question": "According to the passage, how much is the meal allowance?"},
     "refers to its source"),
    ({"expected_answer": "The document says 40 euros a day."}, "refers to its source"),
    ({"question": "They give how much per day for meals on trips?"}, "not self-contained"),
    ({"question": "What does this policy allow for meals each day?"}, "not self-contained"),
    ({"required_facts": ["forty euros"]}, "not copied from the expected answer"),
    ({"expected_answer": "Employees get 40 euros plus a taxi voucher and snacks.",
      "required_facts": ["40 euros"]}, "of the answer's words are in the evidence"),
    ({"question": "The daily meal allowance is 40 euros?"}, "copies the quote"),
    ({"required_facts": []}, "1 to 3 non-empty texts"),
    ({"expected_answer": ""}, "non-empty texts"),
])
def test_each_code_check_catches_its_problem(change, words):
    problems = question_problems({**GOOD, **change}, QUOTE)
    assert any(words in problem for problem in problems), problems


def test_an_instruction_is_a_question_too():
    listed = dict(GOOD, question="List the daily meal allowance for business trips.")
    assert question_problems(listed, QUOTE) == []


def test_step_b_writes_once_when_the_question_passes():
    llm, prompts = scripted(writes=[GOOD])
    reply, problems = write_question(llm, facts()[1:2], "numeric")
    assert problems == [] and reply == GOOD and len(prompts) == 1
    sent = json.loads(prompts[0])
    assert sent["type"] == "numeric" and "quote" in sent["facts"][0]
    assert "doc_id" not in sent["facts"][0]                  # only the facts, nothing else


def test_step_b_writes_again_once_with_the_problems_listed():
    bad = dict(GOOD, required_facts=["forty euros"])
    llm, prompts = scripted(writes=[bad, GOOD])
    reply, problems = write_question(llm, facts()[1:2], "numeric")
    assert problems == [] and len(prompts) == 2
    assert "failed these checks: required facts not copied" in prompts[1]


def test_step_b_reports_the_problems_when_the_second_try_fails_too():
    bad = dict(GOOD, required_facts=["forty euros"])
    reply, problems = write_question(scripted(writes=[bad])[0], facts()[1:2], "numeric")
    assert problems and "not copied" in problems[0]


def test_a_record_passes_check_golden_and_keeps_its_provenance():
    fact = facts()[1:2]
    record = build_record("g-0001", GOOD, fact, "numeric",
                          {"generator": "scripted", "prompts": VERSIONS})
    assert check_golden([record], {"travel.md": TEXT})["problems"] == []
    assert record["validated"] is False and record["answerable"] is True
    assert record["expected_evidence"][0]["quote"] == "The daily meal allowance is 40 euros."
    assert record["provenance"]["prompts"] == VERSIONS and VERSIONS["write"] == "write-2"


def test_the_prompts_say_that_quotes_are_checked_and_name_their_shape():
    assert "code checks every quote" in FACTS["text"]
    assert '"required_facts"' in WRITE["text"] and "the passage" in WRITE["text"]


def test_offsets_are_in_the_document_for_a_passage_that_does_not_start_it():
    text = ("Intro. " + "word " * 150 + "\n\nThe hotel limit is 150 euros per night in every "
            "city. " + "more " * 60)
    later = split_passages("hotel.md", text)[-1]
    assert later["start"] > 0
    item = [{"statement": "Hotels: 150 euros.", "quote": "The hotel limit is 150 euros per "
             "night in every city.", "kind": "numeric"}]
    fact = extract_facts(scripted(item)[0], later)[0][0]
    assert text[fact["start"]:fact["end"]] == fact["quote"]


def test_a_plural_in_the_answer_still_counts_as_the_evidence_word():
    quote = ["A receipt is needed for every meal above 15 euros."]
    reply = {"question": "When do I need receipts for meals on a business trip?",
             "expected_answer": "Receipts are needed for meals above 15 euros.",
             "required_facts": ["15 euros"]}
    assert question_problems(reply, quote) == []


def test_a_fact_question_can_use_any_kind_of_fact_when_no_plain_fact_exists():
    numeric_only = [fact for fact in facts() if fact["kind"] == "numeric"]
    assert pick_facts(numeric_only, "fact", random.Random(0)) == numeric_only


def test_a_procedural_question_takes_the_longest_steps_quote():
    steps = [{"kind": "procedural", "quote": "Book it online."},
             {"kind": "procedural", "quote": "Open the portal, choose a hotel, then confirm."}]
    assert pick_facts(steps, "procedural", random.Random(0)) == [steps[1]]
