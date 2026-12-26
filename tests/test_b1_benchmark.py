"""Tests for the B1 benchmark's planted corpus and its scorer (tools/benchmarks)."""

import sys
from pathlib import Path

import pytest

BENCHMARKS = Path(__file__).resolve().parents[1] / "tools" / "benchmarks"
# the source package on PyPI has the tests but not tools/: skip before importing from it
if not BENCHMARKS.is_dir():
    pytest.skip("tools/ is not in this copy", allow_module_level=True)
sys.path.insert(0, str(BENCHMARKS))

from b1_corpus import ATTRIBUTES, build_corpus  # noqa: E402
from b1_score import has_value, score_records  # noqa: E402


@pytest.fixture(scope="module")
def corpus():
    return build_corpus(count=12, seed=3)


def record(fact, documents, answer=None, start=None, question=None, record_id="g-0001"):
    start = fact["start"] if start is None else start
    span = {"doc_id": fact["doc_id"], "start": start, "end": fact["end"],
            "quote": documents[fact["doc_id"]][start:fact["end"]]}
    return {"id": record_id, "task_type": fact["kind"], "answerable": True,
            "question": question or f"What about the {fact['entity']}?",
            "expected_answer": answer if answer is not None else " ".join(fact["values"]),
            "expected_evidence": [span]}


def test_the_corpus_is_the_same_for_a_seed_and_every_fact_is_where_it_says(corpus):
    documents, truth = corpus
    assert build_corpus(count=12, seed=3) == corpus
    assert len(documents) == 12 and len(set(truth["entities"].values())) == 12
    for fact in truth["facts"]:
        sentence = documents[fact["doc_id"]][fact["start"]:fact["end"]]
        assert fact["entity"] in sentence and all(value in sentence for value in fact["values"])
    for doc_id, absent in truth["absent"].items():
        present = {f["attribute"] for f in truth["facts"] if f["doc_id"] == doc_id}
        assert len(absent) == 2 and present | set(absent) == set(ATTRIBUTES)


def test_a_number_counts_only_as_a_whole_number():
    assert has_value("15", "hold it for 15 seconds") and not has_value("5", "for 15 seconds")
    assert has_value("Arto Kell", "designed by arto  kell.") and not has_value("24", "240 g")


def test_a_right_record_scores_right_and_a_wrong_value_does_not(corpus):
    documents, truth = corpus
    fact = truth["facts"][0]
    right = record(fact, documents)
    wrong = record(fact, documents, answer="It is 999 or nobody.", record_id="g-0002")
    rows = score_records([right, wrong], documents, truth)["rows"]
    assert rows[0]["answer_ok"] and rows[0]["evidence_ok"] and rows[0]["names_product"]
    assert rows[1]["evidence_ok"] and not rows[1]["answer_ok"]


def test_evidence_that_misses_the_value_or_the_fact_is_wrong(corpus):
    documents, truth = corpus
    fact = truth["facts"][0]
    intro = dict(record(fact, documents), expected_evidence=[
        {"doc_id": fact["doc_id"], "start": 0, "end": 20, "quote": documents[fact["doc_id"]][:20]}])
    scores = score_records([intro], documents, truth)
    assert scores["rows"][0]["evidence_ok"] is False and scores["rows"][0]["answer_ok"] is False
    assert scores["numbers"]["evidence_precision"] == (0, 1)


def test_an_unanswerable_question_is_valid_when_the_attribute_is_absent(corpus):
    documents, truth = corpus
    doc_id, entity = next(iter(truth["entities"].items()))
    absent, present = truth["absent"][doc_id], next(f for f in truth["facts"]
                                                    if f["doc_id"] == doc_id)
    words = {"warranty": "warranty", "weight": "weight", "price": "price", "battery": "battery",
             "assembly": "factory", "designer": "designer", "case": "case material",
             "reset": "reset", "overheat": "overheat", "refund": "refund"}
    asked = [{"id": f"u-{n}", "task_type": "unanswerable", "answerable": False,
              "question": question} for n, question in enumerate([
                  f"What is the {words[absent[0]]} of the {entity}?",
                  f"What is the {words[present['attribute']]} of the {entity}?",
                  "What is the warranty of the Unknown Z1 toaster?",
                  f"Which colour does the {entity} come in?"])]
    rows = score_records(asked, documents, truth)["rows"]
    assert [row["valid"] for row in rows] == [True, None, True, True]    # Z1 does not exist


def test_the_product_name_is_not_read_as_an_attribute():
    documents = {"sheet-001.md": "The Corvel K1 heater weighs 400 grams without its cable."}
    truth = {"facts": [], "absent": {"sheet-001.md": ["overheat"]},
             "entities": {"sheet-001.md": "Corvel K1 heater"}}
    asked = {"id": "u-1", "task_type": "unanswerable", "answerable": False,
             "question": "What is the weight of the Corvel K1 heater?"}
    assert score_records([asked], documents, truth)["rows"][0]["valid"] is None
    made_up = dict(asked, question="What is the weight of the Corvel K2 heater?")
    assert score_records([made_up], documents, truth)["rows"][0]["valid"] is True
    other_kind = dict(asked, question="What is the weight of the Corvel K1 drone?")
    assert score_records([other_kind], documents, truth)["rows"][0]["valid"] is True
    not_a_kind = dict(asked, question="Is the Corvel K1 heavy to carry around?")
    assert score_records([not_a_kind], documents, truth)["rows"][0]["valid"] is not True
