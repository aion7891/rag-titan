"""Tests for the golden set score: weights, the mean of the parts that apply, advice."""

import json

import pytest

from rag_titan.evaluation.brief import load_brief
from rag_titan.evaluation.golden_score import PARTS, golden_score, parse_weights
from rag_titan.evaluation.golden_score.score import advice, combine


def record(number, task_type="fact", **extra):
    """A small valid golden record, checked by a person."""
    base = {"id": f"q{number}", "question": f"Question {number} about annual leave days?",
            "expected_answer": "Employees get 25 days of annual leave.",
            "expected_evidence": ["Employees get 25 days of annual leave."],
            "required_facts": ["25"], "task_type": task_type, "validated": True}
    base.update(extra)
    return base


def test_weights_default_to_one_and_read_text_or_dict():
    assert parse_weights(None) == {letter: 1.0 for letter in PARTS}
    assert parse_weights("V=2, r=0.5")["V"] == 2.0 and parse_weights("V=2,r=0.5")["R"] == 0.5
    assert parse_weights({"e": 0})["E"] == 0.0
    for wrong in ("V2", "X=1", "V=-1", {"V": -1}, {"V": True}, {"V": "2"}, ["V=2"]):
        with pytest.raises(ValueError):
            parse_weights(wrong)


def test_the_score_is_the_weighted_mean_of_the_parts_that_apply():
    parts = {"C": {"score": 1.0, "weight": 1.0}, "V": {"score": 0.5, "weight": 3.0},
             "R": {"score": None, "weight": 5.0}, "E": {"score": 0.0, "weight": 0.0}}
    assert combine(parts) == round(100 * (1.0 + 1.5) / 4)        # R n/a, E weight 0
    assert combine({"R": {"score": None, "weight": 1.0}}) is None
    assert combine({"C": {"score": 1.0, "weight": 0.0}}) is None      # every weight 0


def test_golden_score_reports_every_part_readiness_and_counts(tmp_path):
    records = [record(n) for n in range(6)] + [record(9, "numeric", validated=False)]
    path = tmp_path / "golden.json"
    path.write_text(json.dumps(records), encoding="utf-8")
    report = golden_score(str(path), weights="V=2")
    assert report["questions"] == 7 and list(report["parts"]) == list(PARTS)
    assert report["parts"]["R"]["score"] is None                  # no brief
    assert report["parts"]["V"]["weight"] == 2.0 and report["parts"]["V"]["missing"] == ["q9"]
    c, s, v, e = (report["parts"][letter]["score"] for letter in "CSVE")
    assert report["score"] == round(100 * (c + s + 2 * v + e) / 5)
    assert {row["stage"] for row in report["readiness"]} >= {"chunking", "answer"}


def test_the_brief_adds_risks_and_documents_check_quotes():
    records = [record(1), record(2, expected_evidence=["Employees get 30 days of leave."])]
    documents = {"hr.md": "Employees get 25 days of annual leave."}
    brief = load_brief("Risks: wrong leave days; parking fines")
    report = golden_score(records, documents=documents, brief=brief)
    assert report["parts"]["R"]["score"] == 0.5
    assert report["parts"]["E"]["score"] == 0.5


def test_advice_starts_with_the_part_that_costs_most():
    records = [record(1, validated=False), record(2, validated=False), record(3, "numeric")]
    report = golden_score(records, weights="V=3")
    assert report["advice"][0] == "judge or check 2 more questions (rag-titan golden judge)"
    assert any(line.startswith("add questions of type") for line in report["advice"])
    full = {"C": {"score": 1.0, "weight": 1.0, "missing": []}}
    assert advice(full) == []


def test_bad_golden_files_are_refused():
    with pytest.raises(ValueError):
        golden_score([])
    with pytest.raises(FileNotFoundError):
        golden_score("no-such-golden.json")
