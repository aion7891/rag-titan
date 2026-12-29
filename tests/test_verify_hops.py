"""Check 4 of a multi-hop question: other passages with the shared term as its second hop."""

from linked_fakes import PASSAGES, evidence_verifier, facts_of

from rag_titan.evaluation.generate import split_passages
from rag_titan.evaluation.golden_metadata import check_metadata
from rag_titan.evaluation.verify import PassageIndex
from rag_titan.evaluation.verify.cascade import verify_question
from rag_titan.evaluation.verify.hops import find_other_hops
from rag_titan.evaluation.verify.prompts import ROUND_TRIP
from rag_titan.llm import FunctionLLM

INDEX = PassageIndex(PASSAGES)
KETTLE, LAMP, STUDIO = PASSAGES
FIRST = facts_of(KETTLE)
LAST = facts_of(STUDIO)[0]
ANSWER = f"{FIRST[0]['quote']} {LAST['quote']}"


def span(fact):
    return {key: fact[key] for key in ("doc_id", "start", "end", "quote")}


def record(evidence=None, terms=("arto kell",)):
    return {"id": "g-0001", "question": "In which town works the designer of the Nimbra K4 kettle?",
            "expected_answer": ANSWER, "required_facts": ["Saltmere"],
            "expected_evidence": evidence or [span(FIRST[0]), span(LAST)], "answerable": True,
            "task_type": "multi_hop", "validated": False,
            "provenance": {"shared_terms": list(terms)}}


def verifier(other_hops=None):
    """The scripted verifier, keeping the evidence of every round trip."""
    asked = []

    def answer(messages):
        if messages[0]["content"] == ROUND_TRIP["text"]:
            asked.append(messages[-1]["content"].split("Evidence:\n")[1])
        return evidence_verifier(messages, other_hops=other_hops)
    return FunctionLLM(answer, model="checker"), asked


def test_another_passage_with_the_term_that_says_nothing_is_only_related():
    model, asked = verifier()
    result = verify_question(record(), model, INDEX, False)
    assert result["decision"] == "accept" and "several_answers" not in result["tags"]
    assert result["record"]["related_evidence"] == [
        {"doc_id": "lamp.md", "start": 0, "end": len(LAMP["text"])}]
    assert "alternatives" in result["record"]["validation"]["checks"]
    assert f"- {FIRST[0]['quote']}\n- {LAMP['text']}" in asked       # the first hop + the lamp
    check_metadata(result["record"])


def test_another_answer_through_the_shared_term_waits_for_review():
    model, _ = verifier(other_hops="The Wendro E1 desk lamp.")
    result = verify_question(record(), model, INDEX, False)
    assert result["decision"] == "review" and "several_answers" in result["tags"]
    assert result["note"].startswith(f"several answers: lamp.md@0-{len(LAMP['text'])} also")
    assert result["alternatives"]["other_answers"] == 1


def test_the_same_answer_through_another_passage_is_an_alternative_second_hop():
    model, _ = verifier(other_hops=ANSWER)
    result = verify_question(record(), model, INDEX, False)
    assert "several_answers" not in result["tags"] and result["decision"] != "drop"
    assert result["record"]["alternative_evidence"] == [
        {"doc_id": "lamp.md", "start": 0, "end": len(LAMP["text"]), "quote": LAMP["text"]}]
    check_metadata(result["record"])


def test_the_first_hop_is_every_span_before_the_passage_that_answers():
    model, asked = verifier()
    find_other_hops(model, record([span(LAST), span(FIRST[0])]), INDEX)
    assert asked == [f"- {LAST['quote']}\n- {LAMP['text']}"]        # it starts from the studio
    model, asked = verifier()
    find_other_hops(model, record([span(FIRST[0]), span(FIRST[1]), span(LAST)]), INDEX)
    assert asked == [f"- {FIRST[0]['quote']}\n- {FIRST[1]['quote']}\n- {LAMP['text']}"]


def test_only_other_passages_that_name_a_shared_term_are_asked():
    garden = split_passages("garden.md", "The town garden opens at nine and closes at six.")
    model, asked = verifier()
    find_other_hops(model, record(), PassageIndex(PASSAGES + garden))
    assert asked == [f"- {FIRST[0]['quote']}\n- {LAMP['text']}"]


def test_without_shared_terms_or_beyond_the_cap_nothing_is_asked():
    model, asked = verifier()
    assert find_other_hops(model, record(terms=()), INDEX) is None
    assert find_other_hops(model, record([span(LAST)]), INDEX) is None
    assert find_other_hops(model, record(), INDEX, most=0)["related_evidence"] == []
    assert asked == []
    result = verify_question(record(terms=()), model, INDEX, False)
    assert result["decision"] == "accept"
    assert not any(LAMP["text"] in evidence for evidence in asked)  # no second hop was tried
