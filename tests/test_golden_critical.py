"""Tests for critical questions: marking them, the trust check and the release gate."""

import json

import pytest

from rag_titan.evaluation.brief import load_brief
from rag_titan.evaluation.critical import (
    check_critical_trusted,
    critical_ids,
    critical_lines,
    critical_results,
    gate_blocks,
    mark_critical,
)
from rag_titan.evaluation.golden import load_golden
from rag_titan.evaluation.trust import judge_passed, record_fingerprint

QUOTE = "Refunds take 14 days."


def golden(tmp_path, records=None):
    """Write a small golden file and return its path."""
    records = records or [
        {"id": "q1", "question": "How long do refunds take?", "expected_answer": QUOTE,
         "expected_evidence": [QUOTE], "required_facts": ["14 days"]},
        {"id": "q2", "question": "How many leave days?", "expected_answer": "25 days.",
         "expected_evidence": ["25 days."], "required_facts": ["25"]},
        {"id": "q3", "question": "Is there a gym?", "answerable": False}]
    path = tmp_path / "golden.json"
    path.write_text(json.dumps(records), encoding="utf-8")
    return path


def test_critical_must_be_true_or_false():
    load_golden([{"id": "q1", "question": "Refunds?", "critical": True}])
    with pytest.raises(ValueError, match="'critical' must be true or false"):
        load_golden([{"id": "q1", "question": "Refunds?", "critical": "yes"}])


def test_mark_and_unmark_by_id(tmp_path):
    path = golden(tmp_path)
    result = mark_critical(path, ids=["q1", "q3"])
    assert result["changed"] == ["q1", "q3"] and result["critical"] == ["q1", "q3"]
    assert critical_ids(json.loads(path.read_text(encoding="utf-8"))) == ["q1", "q3"]
    assert mark_critical(path, ids=["q1"])["changed"] == []            # already marked
    assert mark_critical(path, ids=["q1"], unmark=True)["critical"] == ["q3"]
    assert mark_critical(path, unmark=True)["changed"] == ["q3"]       # every question
    assert "critical" not in path.read_text(encoding="utf-8")


def test_wrong_ids_and_nothing_to_mark_are_refused(tmp_path):
    path = golden(tmp_path)
    before = path.read_text(encoding="utf-8")
    with pytest.raises(ValueError, match="no golden question with the id q9"):
        mark_critical(path, ids=["q1", "q9"])
    with pytest.raises(ValueError, match="give the ids"):
        mark_critical(path)
    with pytest.raises(ValueError, match="no Risks"):
        mark_critical(path, from_risks=load_brief("Who asks: new staff"))
    assert path.read_text(encoding="utf-8") == before                 # nothing written


def test_risks_mark_the_questions_that_cover_them(tmp_path):
    path = golden(tmp_path)
    brief = load_brief("Risks: wrong refund days; parking fines")
    result = mark_critical(path, from_risks=brief)
    assert result["risks"] == {"wrong refund days": ["q1"], "parking fines": []}
    assert result["critical"] == ["q1"]


def test_marking_keeps_the_judge_verdict(tmp_path):
    record = json.loads(golden(tmp_path).read_text(encoding="utf-8"))[0]
    record["validation"] = {"judge": {"status": "pass", "record": record_fingerprint(record)}}
    path = golden(tmp_path, [record])
    mark_critical(path, ids=["q1"])
    assert judge_passed(json.loads(path.read_text(encoding="utf-8"))[0])


def test_a_critical_question_below_the_level_is_an_error():
    records = [{"id": "q1", "question": "Refunds?", "critical": True},
               {"id": "q2", "question": "Leave?"},
               {"id": "q3", "question": "Gym?", "critical": True, "validated": True}]
    with pytest.raises(ValueError, match=r"critical questions not checked enough .*q1 \(not "):
        check_critical_trusted(records, "judged")
    check_critical_trusted(records, False)                            # every question counts
    check_critical_trusted(records[1:], True)                         # q2 is not critical


def test_the_gate_needs_a_known_pass_for_every_critical_question():
    records = [{"id": f"q{n}", "question": "?", "critical": n != 5} for n in range(1, 6)]
    outcomes = [{"id": "q1", "passed": True}, {"id": "q2", "passed": False},
                {"id": "q3", "passed": None}, {"id": "q5", "passed": False}]
    gate = critical_results(records, outcomes)
    assert gate == {"critical": 4, "passed": ["q1"], "failed": ["q2"], "unknown": ["q3"],
                    "not_asked": ["q4"]}
    assert gate_blocks(gate)
    lines = critical_lines(gate, [{"id": "q2", "code": "WRONG_ANSWER"}])
    assert lines[0] == "Critical questions: 1 of 4 passed, 3 block the release"
    assert lines[1:] == ["  q2: failed (WRONG_ANSWER)",
                         "  q3: result unknown (no answer label to tell)", "  q4: not asked"]
    clean = critical_results(records[:1], [{"id": "q1", "passed": True}])
    assert not gate_blocks(clean) and critical_lines(clean) == ["Critical questions: 1 of 1 passed"]
    assert critical_results(records[4:], outcomes) is None and critical_lines(None) == []
    assert critical_results(None, outcomes) is None and not gate_blocks(None)
    unknown_only = critical_results(records[2:3], outcomes)      # q3: result unknown
    not_asked_only = critical_results(records[3:4], outcomes)    # q4: not asked
    assert gate_blocks(unknown_only) and gate_blocks(not_asked_only)
