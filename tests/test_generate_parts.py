"""Tests for the parts of generate_golden(): counting, waves, the run context and the numbers."""

import pytest
from generate_fakes import DOCUMENTS, Models

from rag_titan.evaluation import golden_from_questions
from rag_titan.evaluation.generate.generate import _count
from rag_titan.evaluation.generate.outputs import quality_of
from rag_titan.evaluation.generate.passages import split_passages
from rag_titan.evaluation.generate.run_context import make_context, waves
from rag_titan.evaluation.runtime import BudgetExhausted
from rag_titan.llm import FunctionLLM


def candidate(question, start=0, kind="fact", decision="accept"):
    record = {"question": question, "task_type": kind,
              "expected_evidence": [{"doc_id": "travel.md", "start": start, "end": start + 30}]}
    return {"record": record, "decision": decision, "dropped_because": None}


def counted(*candidates, wanted=None):
    done, wanted = {}, wanted or {"fact": 5}
    context, kept = {"questions": set(), "used": set()}, []
    for item in candidates:
        _count(item, done, wanted, kept, context)
    return kept, done


def test_a_type_that_has_enough_questions_marks_the_next_one_as_surplus():
    kept, done = counted(candidate("What is the meal allowance?"),
                         candidate("Which class is required for flights?", start=100),
                         wanted={"fact": 1})
    assert [c["decision"] for c in kept] == ["accept", "surplus"] and done == {"fact": 1}


def test_a_question_with_the_evidence_of_a_kept_one_is_a_duplicate_even_in_new_words():
    kept, done = counted(candidate("What is the meal allowance?"),
                         candidate("How much may a traveller spend on meals?"))
    assert kept[1]["decision"] == "drop" and kept[1]["dropped_because"].startswith("duplicate")
    assert done == {"fact": 1}


def test_the_quality_numbers_count_yield_shortfall_and_drop_reasons():
    candidates = [candidate("a?"), candidate("b?"), candidate("c?", decision="review"),
                  dict(candidate("d?", decision="drop"), dropped_because="code checks: short")]
    plan = {"size": 3, "types": {"fact": 2, "numeric": 1}}
    quality = quality_of(candidates, [c["record"] for c in candidates[:2]], plan, {}, None)
    assert quality["yield"] == 0.5 and quality["accept"] == 2 and quality["review"] == 1
    assert quality["short"] == {"numeric": 1}                  # fact has exactly enough
    assert quality["drop_reasons"] == {"code checks": 1} and quality["written"] == 2


def test_waves_skip_items_no_longer_wanted_and_stop_at_the_call_limit():
    seen, kept = [], []

    def work(item):
        seen.append(item)
        if item == 5:
            raise BudgetExhausted("The limit of 1 model calls is reached.")
        return item * 10

    stopped = waves([1, 2, 3, 4, 5, 6], work, 2, lambda item: item != 2, kept.append)
    # The wave [4, 5] stops as a whole; the replies of 4 are cached, so a rerun gets them free.
    assert seen == [1, 3, 4, 5] and kept == [10, 30]
    assert stopped.startswith("The limit of 1")


@pytest.mark.parametrize("name, same", [("writer-model", True), ("checker", False)])
def test_two_objects_of_the_same_model_count_as_the_same_model(tmp_path, name, same):
    writer = Models().writer
    other = FunctionLLM(lambda messages: "x", model=name)
    passages = split_passages("travel.md", DOCUMENTS["travel.md"])
    context = make_context(writer, other, passages, tmp_path, None, False)
    assert context["same_model"] is same


def test_your_question_is_kept_even_when_it_names_its_source(tmp_path):
    models = Models()
    asked = ["According to the IT rules, how long do I have to return my laptop?"]
    result = golden_from_questions(asked, documents=DOCUMENTS, llm=models.writer,
                                   verifier=models.verifier, output=tmp_path / "g.json",
                                   workspace=tmp_path / "ws", show=False)
    assert [r["question"] for r in result["questions"]] == asked
