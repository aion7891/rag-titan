"""Tests for `golden audit`: a stratified sample, the Wilson bound, and the batch it accepts."""

import json

import pytest

from rag_titan.evaluation import load_golden
from rag_titan.evaluation.analysis.intervals import wilson_interval
from rag_titan.evaluation.dataset import check_reviewed
from rag_titan.evaluation.generate.audit import audit_golden, stratified_sample
from rag_titan.evaluation.generate.review_files import today

TYPES = ["fact"] * 30 + ["numeric"] * 20 + ["procedural"] * 8 + ["conditional"] * 2


def records():
    made = [{"id": f"g-{n}", "question": f"Question {n}?", "task_type": kind,
             "expected_answer": "An answer.", "validated": False,
             "validation": {"method": "auto", "confidence": 0.95}}
            for n, kind in enumerate(TYPES)]
    return made + [
        {"id": "low", "question": "Low?", "validation": {"method": "auto", "confidence": 0.7}},
        {"id": "queued", "question": "Queued?", "decision": "review",
         "validation": {"method": "auto", "confidence": 0.95}},
        {"id": "person", "question": "Checked?", "validated": True}]


@pytest.fixture
def golden(tmp_path):
    path = tmp_path / "golden.json"
    path.write_text(json.dumps(records()), encoding="utf-8")
    return path


def answers(*lines, then="c"):
    queue = list(lines)
    return lambda prompt: queue.pop(0) if queue else then


@pytest.mark.parametrize("judged, wrong, upper", [(50, 0, 0.071), (100, 0, 0.037),
                                                  (100, 3, 0.085), (200, 4, 0.050)])
def test_the_wilson_bound_matches_the_design_table(judged, wrong, upper):
    assert wilson_interval(wrong, judged)[1] == pytest.approx(upper, abs=0.001)


def test_the_sample_covers_every_type_in_proportion_and_repeats_with_the_seed():
    pool = records()[:60]
    sample = stratified_sample(pool, 20, seed=1)
    kinds = [record["task_type"] for record in sample]
    assert (kinds.count("fact"), kinds.count("numeric"), kinds.count("procedural")) == (10, 7, 2)
    assert kinds.count("conditional") == 1 and len(sample) == 20     # at least one of each
    assert len(stratified_sample(pool, 50, seed=1)) == 50
    assert [r["id"] for r in stratified_sample(pool, 20, seed=1)] == [r["id"] for r in sample]
    assert len(stratified_sample(pool, 500, seed=1)) == 60


def test_a_good_sample_accepts_the_batch(golden):
    result = audit_golden(golden, size=50, ask=answers(), show=lambda text: None, batch="b1")
    assert result["accepted"] and result["batch"] == "b1" and result["pool"] == 60
    assert result["error_upper"] == pytest.approx(0.0713, abs=0.0005)
    kept = {r["id"]: r for r in load_golden(golden)}
    methods = [kept[f"g-{n}"]["validation"]["method"] for n in range(60)]
    assert methods.count("human") == result["judged"] and result["marked"] == 60 - methods.count(
        "human")
    batch = next(r for r in kept.values() if r.get("validation", {}).get("method") == "batch")
    assert batch["validation"] == {"method": "batch", "batch": "b1", "error_upper": 0.0713,
                                   "sample": result["judged"], "errors": 0, "confidence": 0.95,
                                   "at": today()}
    assert kept["low"]["validation"]["method"] == "auto"            # not in the batch
    assert kept["queued"]["validation"]["method"] == "auto"
    usable = [r for r in kept.values() if r["id"] not in ("low", "queued")]
    assert check_reviewed(usable, "batch") == usable


def test_too_many_wrong_answers_accept_nothing_and_reject_the_wrong_ones(golden):
    shown = []
    result = audit_golden(golden, size=20, ask=answers("w", "bad", "w", "worse"),
                          show=shown.append)
    assert not result["accepted"] and result["marked"] == 0 and result["wrong"] == 2
    kept = load_golden(golden)
    methods = [r.get("validation", {}).get("method") for r in kept]
    assert len(kept) == 61 and "batch" not in methods
    rejected = (golden.parent / "golden.rejected.jsonl").read_text(encoding="utf-8")
    assert [json.loads(line)["reason"] for line in rejected.splitlines()] == ["bad", "worse"]
    assert "Not accepted (over 10%)" in shown[-1]


def test_quitting_decides_on_what_was_checked(golden):
    result = audit_golden(golden, size=50, ask=answers("c", "x", "c", "q"),
                          show=lambda text: None)
    assert result["judged"] == 2 and not result["accepted"]
    nothing = audit_golden(golden, size=5, ask=answers("q"), show=lambda text: None)
    assert nothing["judged"] == 0 and nothing["error_upper"] is None


def test_nothing_to_audit_and_a_bad_size_are_clear_errors(tmp_path):
    path = tmp_path / "golden.json"
    path.write_text(json.dumps([{"id": "q", "question": "?", "validated": True}]))
    with pytest.raises(ValueError, match="No question to audit"):
        audit_golden(path, ask=answers(), show=lambda text: None)
    with pytest.raises(ValueError, match="size must be a whole number"):
        audit_golden(path, size=0)


def test_a_rare_type_is_still_checked_and_the_order_is_mixed():
    pool = [{"id": f"f{n}", "task_type": "fact"} for n in range(59)] + [
        {"id": "n0", "task_type": "numeric"}]
    assert "n0" in [r["id"] for r in stratified_sample(pool, 5, seed=0)]
    kinds = [r["task_type"] for r in stratified_sample(records()[:60], 20, seed=1)]
    assert kinds != sorted(kinds, key=["conditional", "fact", "numeric", "procedural"].index)


def test_the_reviewer_name_is_kept_with_each_check_and_the_batch(golden):
    audit_golden(golden, size=50, ask=answers(), show=lambda text: None, batch="b1", by="Asha")
    signed = [record["validation"] for record in load_golden(golden)
              if record.get("validation", {}).get("method") in ("human", "batch")]
    assert {block["method"] for block in signed} == {"human", "batch"}
    assert all(block["by"] == "Asha" and block["at"] == today() for block in signed)
