"""Tests for B2 (tools/benchmarks): SQuAD records, their corruptions, and the numbers."""

import json
import sys
from pathlib import Path

import pytest

BENCHMARKS = Path(__file__).resolve().parents[1] / "tools" / "benchmarks"
if not BENCHMARKS.is_dir():
    pytest.skip("tools/ is not in this copy", allow_module_level=True)
sys.path.insert(0, str(BENCHMARKS))

from b2_score import b2_numbers  # noqa: E402
from b2_squad import build_b2, load_squad  # noqa: E402

FIRST = ("The castle was built in 1066 by the Normans. It stands on a hill above the town. "
         "Its walls are twelve metres high.")
SECOND = ("The town market opens every Saturday morning in the square. Fishermen sell the "
          "catch of the night there.")


def qa(question, answer, context, impossible=False):
    return {"id": question, "question": question, "is_impossible": impossible,
            "answers": [] if impossible else [{"text": answer,
                                               "answer_start": context.index(answer)}]}


ARTICLES = [{"title": "Castle", "paragraphs": [
    {"context": FIRST, "qas": [qa("When was the castle built?", "1066", FIRST),
                               qa("How high are its walls?", "twelve metres", FIRST),
                               qa("Who owns it now?", "", FIRST, impossible=True)]},
    {"context": SECOND, "qas": [qa("When does the market open?", "every Saturday morning",
                                   SECOND)]}]}]


def test_records_keep_the_human_label_and_the_paragraph_that_holds_it():
    documents, human, corrupted = build_b2(ARTICLES, size=3, seed=0)
    assert set(documents) == {"Castle#0", "Castle#1"} and len(human) == 3
    built = next(r for r in human if r["question"] == "When was the castle built?")
    assert built["expected_answer"] == "1066" and built["required_facts"] == ["1066"]
    [span] = built["expected_evidence"]
    assert span["quote"] == FIRST and (span["start"], span["end"]) == (0, len(FIRST))
    assert documents[span["doc_id"]][span["start"]:span["end"]] == span["quote"]


def test_the_required_fact_is_the_shortest_answer_the_people_marked():
    question = qa("How high are its walls?", "Its walls are twelve metres high", FIRST)
    question["answers"].append({"text": "twelve metres", "answer_start": FIRST.index("twelve")})
    question["answers"].append({"text": "twelve feet", "answer_start": 0})   # not in the text
    article = {"title": "Castle", "paragraphs": [{"context": FIRST, "qas": [question]}]}
    [record] = build_b2([article], size=1)[1]
    assert record["expected_answer"] == "Its walls are twelve metres high"
    assert record["required_facts"] == ["twelve metres"]


def test_corruptions_swap_the_answer_or_move_the_evidence_away():
    documents, human, corrupted = build_b2(ARTICLES, size=3, seed=0)
    kinds = {record["corruption"] for record in corrupted}
    assert kinds == {"answer swapped", "evidence moved"}
    for record in corrupted:
        source = next(r for r in human if record["id"].startswith(r["id"]))
        if record["corruption"] == "answer swapped":
            assert record["expected_answer"] != source["expected_answer"]
            assert record["required_facts"][0].lower() not in \
                source["expected_evidence"][0]["quote"].lower()
        else:
            quote = record["expected_evidence"][0]["quote"]
            assert source["expected_answer"].lower() not in quote.lower()
            assert record["expected_evidence"][0]["doc_id"] != source["expected_evidence"][0][
                "doc_id"]


def test_a_file_that_is_not_squad_is_refused(tmp_path):
    path = tmp_path / "x.json"
    path.write_text(json.dumps([1, 2]))
    with pytest.raises(ValueError, match="not a SQuAD file"):
        load_squad(path)


def test_the_numbers_count_accepts_rejects_and_bands():
    def row(human, decision, confidence, corruption=None, facts=True, tags=()):
        return {"human": human, "decision": decision, "confidence": confidence,
                "corruption": corruption, "facts_agree": facts, "tags": list(tags)}
    rows = [row(True, "accept", 1.0), row(True, "review", 0.855), row(True, "drop", 0.0,
                                                                        facts=True),
            row(False, "drop", 0.0, "answer swapped", facts=False),
            row(False, "accept", 1.0, "evidence moved")]
    numbers = b2_numbers(rows)
    assert numbers["human_accepted"] == (1, 3) and numbers["human_kept"] == (2, 3)
    assert numbers["corrupted_rejected"] == (1, 2) and numbers["human_facts_agree"] == (3, 3)
    assert numbers["by_corruption"] == {"answer swapped": (1, 1), "evidence moved": (0, 1)}
    assert numbers["calibration"] == [{"band": "below 0.6", "records": 2, "right": 1},
                                      {"band": "0.6 to 0.9", "records": 1, "right": 1},
                                      {"band": "0.9 and above", "records": 2, "right": 1}]
