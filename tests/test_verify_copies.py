"""Check 4 for evidence in several passages: copies of the evidence sentences, found by code."""

from rag_titan.evaluation.generate import split_passages
from rag_titan.evaluation.verify import PassageIndex
from rag_titan.evaluation.verify.cascade import verify_question
from rag_titan.evaluation.verify.copies import _overlap, _subject, find_copies
from rag_titan.evaluation.verify.prompts import ROUND_TRIP
from rag_titan.llm import FunctionLLM

PRICE = "The Ostrik E5 projector costs 347 euros in every shop."
CHANGED = "The Ostrik E5 projector costs 375 euros in every shop."
WEIGHT = "The Ostrik E5 projector weighs 490 grams without its cable."
LAMP = "The Brisca P1 lamp costs 375 euros in every shop."
DOCUMENTS = {
    "sheet.md": f"{PRICE} {WEIGHT} It is assembled in Corrow.",
    "catalog-a.md": f"{CHANGED} {WEIGHT}",
    "catalog-b.md": f"Spring list. {CHANGED}",
    "lamp.md": f"{LAMP} The Ostrik E5 projector costs less in the spring sale. The Ostrik E6 "
               "projector costs 375 euros in every shop.",
    "flyer.md": "The Ostrik E5 projector weighs 490 grams.",
    "studio.md": "Arto Marsh runs a small design studio in the town of Corrow.",
    "people.md": "Teo Fenn runs a small design studio in the town of Corrow. Arto Marsh runs a "
                 "small design studio in the town of Tamsfield.",
    "case.md": "The case of the Zandor R3 scanner is made of walnut wood.",
    "case-b.md": "The case of the Zandor R3 scanner is made of frosted glass.",
}
PASSAGES = [p for name, text in sorted(DOCUMENTS.items()) for p in split_passages(name, text)]
INDEX = PassageIndex(PASSAGES)


def span(doc_id, quote):
    start = DOCUMENTS[doc_id].index(quote)
    return {"doc_id": doc_id, "start": start, "end": start + len(quote), "quote": quote}


def record(*evidence):
    return {"id": "g-1", "question": "Which is heavier, the Ostrik E5 projector or the lamp?",
            "expected_answer": "The Ostrik E5 projector weighs 490 grams.",
            "required_facts": ["490 grams"], "expected_evidence": list(evidence),
            "answerable": True, "task_type": "comparison", "validated": False,
            "provenance": {}}


def test_a_copy_with_another_value_is_a_conflict_and_the_same_words_an_alternative():
    found = find_copies(record(span("catalog-a.md", CHANGED), span("lamp.md", LAMP)), INDEX)
    assert found["conflicts"] == [{**span("sheet.md", PRICE), "answer": PRICE}]
    assert found["alternative_evidence"] == [span("catalog-b.md", CHANGED)]
    # not copies: another subject with the same price (E6), the same subject with few words alike


def test_a_copy_is_listed_once_and_a_quote_with_no_name_has_none():
    found = find_copies(record(span("catalog-a.md", CHANGED), span("catalog-b.md", CHANGED)),
                        INDEX)
    assert found["conflicts"] == [{**span("sheet.md", PRICE), "answer": PRICE}]
    assert found["alternative_evidence"] == []                 # the evidence is not its own copy
    assert find_copies(record(span("catalog-b.md", "Spring list.")), INDEX)["conflicts"] == []


def test_a_shorter_copy_says_the_same_and_spans_that_only_touch_do_not_overlap():
    found = find_copies(record(span("sheet.md", WEIGHT), span("lamp.md", LAMP)), INDEX)
    assert found["alternative_evidence"] == [
        span("catalog-a.md", WEIGHT),
        span("flyer.md", "The Ostrik E5 projector weighs 490 grams.")]   # words left out
    assert found["conflicts"] == []
    first, second = span("sheet.md", PRICE), span("sheet.md", WEIGHT)
    assert not _overlap(first, second) and not _overlap(second, first)
    assert _overlap(first, {**first, "start": first["end"] - 1})


def test_a_linked_question_on_a_changed_copy_waits_for_review():
    def verifier(messages):
        if messages[0]["content"] == ROUND_TRIP["text"]:
            return "It costs 375 euros and weighs 490 grams."
        return "I DO NOT KNOW"
    linked = {**record(span("catalog-a.md", CHANGED), span("sheet.md", WEIGHT)),
              "required_facts": ["375 euros", "490 grams"],
              "expected_answer": "It costs 375 euros and weighs 490 grams."}
    result = verify_question(linked, FunctionLLM(verifier, model="checker"), INDEX, False)
    assert result["decision"] == "review" and "conflict" in result["tags"]
    assert result["note"].startswith("conflict: sheet.md@0-")   # the sheet contradicts its copy
    assert result["record"]["conflicting_evidence"][0]["quote"] == PRICE


def test_a_copy_names_the_subject_and_a_short_sentence_with_a_new_value_is_one():
    studio = "Arto Marsh runs a small design studio in the town of Corrow."
    moved = "Arto Marsh runs a small design studio in the town of Tamsfield."
    found = find_copies(record(span("studio.md", studio), span("lamp.md", LAMP)), INDEX)
    assert found["conflicts"] == [{**span("people.md", moved), "answer": moved}]   # not Teo Fenn
    walnut = "The case of the Zandor R3 scanner is made of walnut wood."
    glass = "The case of the Zandor R3 scanner is made of frosted glass."     # 0.56 of words
    found = find_copies(record(span("case.md", walnut), span("lamp.md", LAMP)), INDEX)
    assert found["conflicts"] == [{**span("case-b.md", glass), "answer": glass}]
    assert _subject("For 375 euros the Ostrik E5 projector is a bargain.") == "ostrik e5"
    assert _subject("It costs 375 euros.") is None                  # a number is no subject
