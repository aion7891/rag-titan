"""Check 4 of a multi-hop question: does its first hop's description fit another thing too?"""

import json

from generate_fakes import verifier_reply

from rag_titan.evaluation.generate import split_passages
from rag_titan.evaluation.golden_metadata import check_metadata
from rag_titan.evaluation.verify import PassageIndex
from rag_titan.evaluation.verify.cascade import verify_question
from rag_titan.evaluation.verify.first_hop import candidates, find_other_first_hops, same_kind
from rag_titan.evaluation.verify.prompts import (
    CANNOT,
    FIRST_HOP,
    FIRST_HOP_JSON,
    ROUND_TRIP,
    VERSIONS,
)
from rag_titan.llm import FunctionLLM

# benchmark B1's case: two routers come with a 30-month warranty
DOCUMENTS = {
    "catalog.md": "The Lumato H4 router comes with a warranty of 30 months.",
    "factory.md": "Every Lumato H4 router is assembled in a factory in Tamsfield.",
    "glaston.md": "The Glaston V2 router comes with a warranty of 30 months.",
    "kettle.md": "The Nimbra K4 kettle comes with a warranty of 30 months.",
    "parsec.md": "The Parsec T8 router comes with a warranty of 24 months.",
    "quirro.md": "If the Quirro B9 router is returned within 30 days, the buyer gets it back.",
    "sheet.md": "The Lumato H4 router has a grey plastic case and was 30 euros cheaper in May.",
}
PASSAGES = [p for name, text in sorted(DOCUMENTS.items()) for p in split_passages(name, text)]
INDEX = PassageIndex(PASSAGES)
GLASTON = DOCUMENTS["glaston.md"]


def span(name):
    return {"doc_id": name, "start": 0, "end": len(DOCUMENTS[name]), "quote": DOCUMENTS[name]}


def record(question="Where is the router that comes with a 30-month warranty assembled?"):
    return {"id": "g-0001", "question": question,
            "expected_answer": "The Lumato H4 router is assembled in a factory in Tamsfield.",
            "required_facts": ["Tamsfield"], "answerable": True, "task_type": "multi_hop",
            "expected_evidence": [span("catalog.md"), span("factory.md")], "validated": False,
            "provenance": {"shared_terms": ["lumato h4"]}}


def checker(reply, words_json="I am not sure."):
    """
    A verifier whose first-hop reply is reply, and whose reply turning its words into JSON is
    words_json; the rest is scripted. asked keeps the user message of both calls.
    """
    asked = []

    def answer(messages):
        system, user = messages[0]["content"], messages[-1]["content"]
        if system in (FIRST_HOP["text"], FIRST_HOP_JSON["text"]):
            asked.append(user)
            return reply if system == FIRST_HOP["text"] else words_json
        if system == ROUND_TRIP["text"]:
            items = [line[2:] for line in user.split("Evidence:\n")[1].split("\n")]
            both = items[-1] == DOCUMENTS["factory.md"] and len(items) > 1
            return " ".join(items) if both else CANNOT       # only the two hops answer
        return verifier_reply(messages)
    return FunctionLLM(answer, model="checker"), asked


def number_of(name, question_record):
    """The number the verifier sees for a document's passage."""
    shown = candidates(question_record, INDEX, ["lumato h4"])
    return 1 + [passage["doc_id"] for passage in shown].index(name)


def fits(*items):
    return json.dumps({"fits": [{"passage": number, "name": name} for number, name in items]})


def test_a_description_that_fits_another_router_waits_for_review():
    model, asked = checker(fits((1, "Glaston V2 router")))
    result = verify_question(record(), model, INDEX, False)
    assert result["decision"] == "review" and "ambiguous_first_hop" in result["tags"]
    assert result["note"].startswith(f"ambiguous first hop: glaston.md@0-{len(GLASTON)} also")
    assert "'Glaston V2 router'" in result["note"]
    assert result["alternatives"]["other_first_hops"] == 1
    check_metadata(result["record"])


def test_the_verifier_sees_only_passages_that_could_fit():
    model, asked = checker(fits())
    find_other_first_hops(model, record(), INDEX)
    [message] = asked
    assert f"MEANT: {DOCUMENTS['catalog.md']}" in message
    assert GLASTON in message and DOCUMENTS["quirro.md"] in message       # both hold "30"
    assert "Parsec" not in message                                          # 24 months
    assert "grey plastic" not in message           # names the shared term: the same router
    assert DOCUMENTS["factory.md"] not in message                           # its own evidence
    assert VERSIONS["first_hop"] == "fh-2"
    model, asked = checker(fits())
    find_other_first_hops(model, {**record(), "provenance": {"shared_terms": ["tamsfield"]}}, INDEX)
    assert f"] {DOCUMENTS['catalog.md']}" not in asked[0]       # its first hop is only MEANT


def test_a_unique_first_hop_is_still_accepted():
    model, _ = checker(fits())
    result = verify_question(record(), model, INDEX, False)
    assert result["decision"] == "accept" and "ambiguous_first_hop" not in result["tags"]
    assert result["alternatives"]["other_first_hops"] == 0


def test_a_name_that_is_not_in_its_passage_or_is_the_meant_thing_is_ignored():
    for name in ("Zandor Q1 router", "Lumato H4", "router", "", None):
        model, _ = checker(fits((1, name)))
        assert find_other_first_hops(model, record(), INDEX)["other_first_hops"] == [], name
    model, _ = checker(fits((9, "Glaston V2"), ("one", "Glaston V2")))     # no such passage
    assert find_other_first_hops(model, record(), INDEX)["other_first_hops"] == []
    model, _ = checker(fits((1, "Glaston V2"), (1, "Glaston V2 router")))
    assert len(find_other_first_hops(model, record(), INDEX)["other_first_hops"]) == 1


def test_a_thing_of_another_kind_fits_only_a_question_about_any_device():
    model, _ = checker(fits((number_of("kettle.md", record()), "Nimbra K4 kettle")))
    assert find_other_first_hops(model, record(), INDEX)["other_first_hops"] == []   # a router
    device = record("Where is the device that comes with a 30-month warranty assembled?")
    model, _ = checker(fits((number_of("kettle.md", device), "Nimbra K4 kettle")))
    [other] = find_other_first_hops(model, device, INDEX)["other_first_hops"]
    assert other["doc_id"] == "kettle.md"
    assert same_kind("Glaston V2", "Which router?") and same_kind("Nimbra kettle", "kettles?")


def test_a_reply_in_words_is_turned_into_json_without_the_passages():
    words = "Passage [1] describes the Glaston V2 router with a 30-month warranty. \\boxed{1}"
    model, asked = checker(words, fits((1, "Glaston V2 router")))
    result = verify_question(record(), model, INDEX, False)
    assert result["decision"] == "review" and "ambiguous_first_hop" in result["tags"]
    first, turned = asked
    assert GLASTON in first and GLASTON not in turned and words in turned
    assert VERSIONS["first_hop_json"] == "fh-json-1"


def test_a_reply_that_cannot_be_read_waits_for_review_never_accepted():
    model, asked = checker("I am not sure.")
    result = verify_question(record(), model, INDEX, False)
    assert len(asked) == 3                    # the words, then the JSON call asked twice
    assert result["decision"] == "review" and "alternatives_unchecked" in result["tags"]
    assert find_other_first_hops(model, record(), INDEX)["checked"] is False


def test_nothing_to_check_asks_nothing():
    model, asked = checker(fits((1, "Glaston V2 router")))
    alone = {**record(), "expected_evidence": [span("factory.md")]}
    assert find_other_first_hops(model, alone, INDEX)["other_first_hops"] == []
    no_terms = {**record(), "provenance": {}}
    assert find_other_first_hops(model, no_terms, INDEX)["other_first_hops"] == []
    found = find_other_first_hops(model, record("Where is the 99-month router assembled?"), INDEX)
    assert found == {"checked": True, "other_first_hops": []}               # no passage has 99
    assert asked == []
