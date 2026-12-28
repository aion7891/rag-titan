"""Required facts: whole words, facts that add to the question, deciding the round trip."""

import json

from generate_fakes import DOCUMENTS, verifier_reply, writer_reply

from rag_titan.evaluation import golden_from_questions
from rag_titan.evaluation.generate.checks import answer_facts, question_problems
from rag_titan.evaluation.generate.prompts import EVIDENCE
from rag_titan.evaluation.generate.writer import build_record
from rag_titan.evaluation.stages.answer_metrics import fact_found, required_fact_coverage
from rag_titan.evaluation.verify import compare
from rag_titan.llm import FunctionLLM

QUOTE = "On a full charge the battery of the Glaston P4 printer lasts 7 hours."


def test_a_fact_is_found_as_whole_words_only():
    assert fact_found("7 hours", "It lasts 7 hours.") and fact_found("7 HOURS", "7 hours")
    assert not fact_found("7 hours", "It lasts 37 hours.")
    assert not fact_found("7 hours", "It lasts 7 hoursish.")
    assert fact_found("74,000 (BP", "about 74,000 (BP) years") and fact_found("$45", "pay $45.")
    assert not fact_found("  ", "anything")


def test_coverage_does_not_count_a_fact_inside_a_bigger_number():
    assert required_fact_coverage("The battery lasts 37 hours.", ["7 hours"]) == 0
    assert required_fact_coverage("The battery lasts 7 hours.", ["7 hours", "battery"]) == 1
    assert required_fact_coverage("anything", []) is None


def test_facts_that_only_repeat_the_question_are_left_out():
    question = "Where are Pemba C3 drones built?"
    assert answer_facts(["Pemba C3 drone", "Fendale"], question) == ["Fendale"]
    assert answer_facts(["The case of the Glaston R3 printer"],
                        "What material is the case of the Glaston R3 printer made from?") == []
    lamp = "What material is the Velura T3 lamp's case made from?"
    assert answer_facts(["Velura T3 lamp's case", "matte ceramic"], lamp) == ["matte ceramic"]
    assert answer_facts(["7", "the"], "How long does it last?") == ["7", "the"]  # no content word


def test_a_written_question_whose_facts_only_repeat_it_fails_the_code_checks():
    reply = {"question": "What material is the case of the Glaston R3 printer made from?",
             "expected_answer": "The case of the Glaston R3 printer is made of aluminium.",
             "required_facts": ["The case of the Glaston R3 printer"]}
    quote = "The case of the Glaston R3 printer is made of aluminium."
    assert any("only repeat the question" in p for p in question_problems(reply, [quote]))
    fixed = {**reply, "required_facts": ["Glaston R3 printer", "aluminium"]}
    assert question_problems(fixed, [quote]) == []
    record = build_record("g-1", fixed, [{"doc_id": "a.md", "start": 0, "end": len(quote),
                                          "quote": quote}], "fact", {})
    assert record["required_facts"] == ["aluminium"]


def test_the_facts_decide_the_round_trip_whatever_the_wording():
    record = {"question": "What is the O2 ground state called?",
              "expected_answer": "triplet oxygen", "required_facts": ["triplet oxygen"]}
    answer = "The O2 molecule in its ground state is referred to as triplet oxygen."
    result = compare(answer, record)
    assert result["agree"] and result["f1"] < 0.5 and result["coverage"] == 1
    assert not compare("It is called singlet oxygen.", record)["agree"]


def test_a_changed_number_disagrees_even_with_almost_the_same_words():
    record = {"question": "For how long does the battery of the Glaston P4 printer last?",
              "expected_answer": QUOTE, "required_facts": ["7 hours", "Glaston P4 printer"]}
    assert compare(QUOTE, record)["agree"]
    assert not compare(QUOTE.replace("7 hours", "37 hours"), record)["agree"]


def test_without_a_fact_that_adds_to_the_question_f1_decides():
    record = {"question": "What material is the case of the Glaston R3 printer made from?",
              "expected_answer": "The case of the Glaston R3 printer is made of aluminium.",
              "required_facts": ["The case of the Glaston R3 printer"]}
    assert compare("The case of the Glaston R3 printer is made of aluminium.", record)["agree"]
    assert not compare("Aluminium.", record)["agree"]                     # F1 below 0.5
    assert compare("Aluminium.", {**record, "required_facts": []})["coverage"] == 0


def test_your_question_keeps_only_the_facts_that_add_to_it(tmp_path):
    def writer(messages):
        if messages[0]["content"] == EVIDENCE["text"]:
            quote = "The daily meal allowance is 40 euros for every traveller."
            return json.dumps({"passage": 1, "quote": quote, "answer": quote,
                               "required_facts": ["daily meal allowance", "40 euros"]})
        return writer_reply(messages)
    result = golden_from_questions(["How much is the daily meal allowance on a trip?"],
                                   documents=DOCUMENTS, llm=FunctionLLM(writer, model="w"),
                                   verifier=FunctionLLM(verifier_reply, model="v"),
                                   output=tmp_path / "mine.json", workspace=tmp_path / "ws",
                                   show=False)
    [record] = result["questions"] + result["review"]
    assert record["required_facts"] == ["40 euros"]
