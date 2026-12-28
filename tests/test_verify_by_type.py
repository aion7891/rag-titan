"""Check 5 by type: numbers in quotes, every passage contributes, multi-hop needs both passages."""

import pytest
from linked_fakes import PASSAGES, evidence_verifier, facts_of

from rag_titan.evaluation.golden_metadata import check_metadata
from rag_titan.evaluation.verify import PassageIndex
from rag_titan.evaluation.verify.by_type import check_by_type, silent_passages
from rag_titan.evaluation.verify.cascade import verify_question
from rag_titan.evaluation.verify.prompts import ALTERNATIVES, ROUND_TRIP
from rag_titan.llm import FunctionLLM

INDEX = PassageIndex(PASSAGES)
KETTLE, STUDIO = facts_of(PASSAGES[0])[0], facts_of(PASSAGES[2])[0]


def span(fact):
    return {key: fact[key] for key in ("doc_id", "start", "end", "quote")}


def linked_record(task_type, required):
    return {"id": "g-0001", "question": "In which town works the designer of the Nimbra K4 kettle?",
            "expected_answer": f"{KETTLE['quote']} {STUDIO['quote']}",
            "required_facts": required, "expected_evidence": [span(KETTLE), span(STUDIO)],
            "answerable": True, "task_type": task_type, "validated": False, "provenance": {}}


def verifier(alone_answers=False):
    """The scripted verifier, keeping the system prompt of every call."""
    asked = []

    def answer(messages):
        asked.append(messages[0]["content"])
        return evidence_verifier(messages, alone_answers)
    return FunctionLLM(answer, model="checker"), asked


def test_a_numeric_answer_needs_its_numbers_in_the_quotes():
    record = {"expected_answer": "It weighs 1.2 kg.", "task_type": "numeric",
              "expected_evidence": [span(facts_of(PASSAGES[0])[1])]}
    assert check_by_type(None, record, INDEX)["passed"]
    typed = check_by_type(None, {**record, "expected_answer": "It weighs 1.5 kg."}, INDEX)
    assert not typed["passed"] and "number" in typed["note"]


def test_every_passage_of_a_comparison_must_give_a_required_fact():
    record = linked_record("comparison", ["Saltmere"])
    assert silent_passages(record, INDEX) == [PASSAGES[0]["id"]]
    typed = check_by_type(None, record, INDEX)
    assert not typed["passed"] and PASSAGES[0]["id"] in typed["note"]
    assert check_by_type(None, linked_record("summary", ["small kitchens", "Saltmere"]),
                         INDEX)["passed"]


def test_a_multi_hop_question_that_needs_both_passages_passes():
    model, asked = verifier()
    typed = check_by_type(model, linked_record("multi_hop", ["Saltmere"]), INDEX)
    assert typed["passed"] and not typed["reclassified"]
    assert asked == [ROUND_TRIP["text"]] * 2                 # each passage alone, once


def test_a_multi_hop_question_one_passage_answers_becomes_a_one_passage_question():
    model, _ = verifier(alone_answers=True)
    record = {**linked_record("multi_hop", ["Saltmere"]), "evidence_order": [0, 1]}
    typed = check_by_type(model, record, INDEX)
    assert typed["reclassified"] and not typed["passed"]
    single = typed["record"]
    assert single["expected_evidence"] == [span(STUDIO)] and single["task_type"] == "fact"
    assert "evidence_order" not in single and PASSAGES[2]["id"] in typed["note"]


def test_one_passage_answers_with_its_whole_text_not_only_its_quote():
    model, _ = verifier(alone_answers=True)
    record = linked_record("multi_hop", ["nine people"])      # in studio.md, not in its quote
    typed = check_by_type(model, record, INDEX)
    assert typed["reclassified"] and typed["record"]["expected_evidence"] == [span(STUDIO)]


def test_the_cascade_skips_check_4_for_several_passages_and_labels_the_hops():
    model, asked = verifier()
    result = verify_question(linked_record("multi_hop", ["Saltmere"]), model, INDEX, False)
    record = result["record"]
    assert result["decision"] == "accept" and "alternatives_skipped" in result["tags"]
    assert ALTERNATIVES["text"] not in asked and result["alternatives"]["skipped"]
    assert "alternatives" not in record["validation"]["checks"]
    assert record["hops"] == 2 and record["evidence_order"] == [0, 1]
    check_metadata(record)


def test_a_reclassified_question_waits_for_review_after_check_4():
    model, asked = verifier(alone_answers=True)
    result = verify_question(linked_record("multi_hop", ["Saltmere"]), model, INDEX, False)
    assert result["decision"] == "review" and result["factors"]["type"] == 0.6
    assert "reclassified" in result["tags"] and "answers it alone" in result["note"]
    assert ALTERNATIVES["text"] in asked                     # one passage now: check 4 runs
    assert result["record"]["hops"] == 1 and result["record"]["task_type"] == "fact"


def test_a_comparison_with_a_silent_passage_waits_for_review():
    model, _ = verifier()
    result = verify_question(linked_record("comparison", ["Saltmere"]), model, INDEX, False)
    assert result["decision"] == "review" and "type_check" in result["tags"]
    assert "no required fact" in result["note"]


@pytest.mark.parametrize("order, message", [([0], "each of the 2 evidence spans once"),
                                            ([0, 0], "each of the 2 evidence spans once"),
                                            ([], "list of span positions"),
                                            (["a", 1], "list of span positions")])
def test_a_wrong_evidence_order_is_refused(order, message):
    with pytest.raises(ValueError, match=message):
        check_metadata({**linked_record("multi_hop", ["Saltmere"]), "evidence_order": order})
