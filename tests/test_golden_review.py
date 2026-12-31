"""Tests for `golden review`: correct, wrong, edit, skip, quit, and files that are never lost."""

import json

import pytest

from rag_titan.evaluation import load_golden
from rag_titan.evaluation.generate.review import review_golden
from rag_titan.evaluation.generate.review_files import save_records, today

AUTO = {"method": "auto", "confidence": 0.95, "checks": ["round_trip"]}
RECORDS = [
    {"id": "g-1", "question": "How much is the meal allowance?", "task_type": "numeric",
     "expected_answer": "The meal allowance is 40 euros a day.", "required_facts": ["40 euros"],
     "expected_evidence": [{"doc_id": "t.md", "start": 0, "end": 30, "quote": "allowance 40"}],
     "validated": False, "validation": AUTO, "decision": "review", "note": "conflict: x"},
    {"id": "g-2", "question": "How long to return a laptop?", "task_type": "fact",
     "expected_answer": "Within 14 days.", "required_facts": ["14 days"],
     "validated": False, "validation": AUTO},
    {"id": "g-3", "question": "Is there a pet allowance?", "answerable": False,
     "task_type": "unanswerable", "validated": False, "validation": AUTO},
    {"id": "g-4", "question": "Already checked?", "expected_answer": "Yes.", "validated": True},
]


@pytest.fixture
def golden(tmp_path):
    path = tmp_path / "golden.json"
    path.write_text(json.dumps(RECORDS), encoding="utf-8")
    return path


def typing(*lines):
    """An ask() that types the lines in order, then Ctrl-D."""
    queue = list(lines)

    def ask(prompt):
        if not queue:
            raise EOFError
        return queue.pop(0)
    return ask


def run(path, *lines):
    shown = []
    result = review_golden(path, ask=typing(*lines), show=shown.append)
    return result, {r["id"]: r for r in load_golden(path)}, "\n".join(shown)


def test_correct_wrong_and_skip_are_saved_and_the_original_is_kept(golden):
    result, records, shown = run(golden, "c", "w", "the year is wrong", "s")
    assert (result["correct"], result["wrong"], result["skipped"], result["left"]) == (1, 1, 1, 1)
    first = records["g-1"]
    assert first["validated"] is True and "decision" not in first and "note" not in first
    assert first["validation"] == {"method": "human", "edited": False, "auto_confidence": 0.95,
                                   "at": today()}
    assert "g-2" not in records and records["g-3"]["validated"] is False
    [line] = (golden.parent / "golden.rejected.jsonl").read_text(encoding="utf-8").splitlines()
    assert json.loads(line) == {"reason": "the year is wrong", "record": RECORDS[1]}
    assert json.loads((golden.parent / "golden.original.json").read_text()) == RECORDS
    assert "Look at: conflict: x" in shown and "[1/3] g-1" in shown       # g-4 is not asked


def test_a_rerun_goes_on_with_what_is_left(golden):
    run(golden, "c", "q")
    result, records, shown = run(golden, "c", "c")
    assert "[1/2] g-2" in shown and result["left"] == 0
    assert json.loads((golden.parent / "golden.original.json").read_text()) == RECORDS


def test_an_edit_changes_the_answer_and_facts_and_validates(golden):
    result, records, shown = run(golden, "e", "It is 45 euros a day.", "45 euros", "q")
    edited = records["g-1"]
    assert (edited["expected_answer"], edited["required_facts"]) == ("It is 45 euros a day.",
                                                                    ["45 euros"])
    assert edited["validation"]["edited"] is True and result["edited"] == 1


def test_an_edit_that_breaks_a_rule_changes_nothing_and_asks_again(golden):
    result, records, shown = run(golden, "e", "It is 45 euros.", "", "e", "", "", "q")
    assert "missing: 40 euros" in shown
    assert records["g-1"]["expected_answer"] == RECORDS[0]["expected_answer"]
    assert records["g-1"]["validated"] is True            # Enter, Enter keeps both: fine
    assert result["edited"] == 1


def test_unanswerable_questions_and_wrong_letters_are_explained(golden):
    result, records, shown = run(golden, "s", "s", "x", "e", "c")
    assert "Type one letter" in shown and "no answer to edit" in shown
    assert "Is it true that no document answers it?" in shown
    assert records["g-3"]["validated"] is True


@pytest.mark.parametrize("stop", [EOFError, KeyboardInterrupt])
def test_ctrl_d_and_ctrl_c_stop_and_keep_what_was_done(golden, stop):
    answers = iter(["c"])

    def ask(prompt):
        try:
            return next(answers)
        except StopIteration:
            raise stop
    review_golden(golden, ask=ask, show=lambda text: None)
    assert load_golden(golden)[0]["validated"] is True


def test_a_failed_save_leaves_the_old_file_whole(golden):
    before = golden.read_text(encoding="utf-8")
    with pytest.raises(TypeError):
        save_records(golden, [{"id": "x", "question": "?", "bad": object()}])
    assert golden.read_text(encoding="utf-8") == before
    assert not [p for p in golden.parent.iterdir() if p.name.endswith(".saving")]


def judged(path, statuses):
    """Give records golden judge blocks: {record id: status}."""
    records = json.loads(path.read_text(encoding="utf-8"))
    for item in records:
        if item["id"] in statuses:
            block = {"status": statuses[item["id"]], "score": 0.5,
                     "reasons": [{"check": "faithfulness", "reason": "claims not in the "
                                                                     "evidence: 1 (a box)"}]}
            item["validation"] = {**item.get("validation", {}), "judge": block}
    path.write_text(json.dumps(records), encoding="utf-8")


def test_the_judge_s_doubts_come_first_with_its_reasons(golden):
    judged(golden, {"g-2": "fix", "g-3": "unsure", "g-1": "pass"})
    result, records, shown = run(golden, "s", "s", "s")
    assert shown.index("[1/3] g-3") < shown.index("[2/3] g-2") < shown.index("[3/3] g-1")
    assert "Judge:    fix (score 0.50)" in shown
    assert "- faithfulness: claims not in the evidence: 1 (a box)" in shown


def test_correct_on_a_question_the_judge_wants_fixed_asks_once_more(golden):
    judged(golden, {"g-1": "fix"})
    result, records, shown = run(golden, "c", "n", "s", "q")
    assert result["skipped"] == 1 and records["g-1"]["validated"] is False
    assert "Type one letter" not in shown
    result, records, shown = run(golden, "c", "y", "q")
    assert records["g-1"]["validated"] is True
    assert records["g-1"]["validation"]["judge"]["status"] == "fix"     # what it said stays


def test_an_edit_drops_the_judge_s_old_verdict(golden):
    judged(golden, {"g-1": "fix"})
    result, records, shown = run(golden, "e", "It is 45 euros a day.", "45 euros", "q")
    assert "judge" not in records["g-1"]["validation"]
