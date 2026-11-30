"""Tests for the funnel and for the rule that decides if an answer was correct."""

import pytest

from rag_titan.evaluation.analysis.funnel import build_funnel
from rag_titan.evaluation.analysis.outcome import answer_outcome


def record(number, lost=None, outcome=True, skipped=(), answerable=True):
    """One attribute_failures() record."""
    return {"id": f"q{number}", "answerable": answerable, "outcome": outcome, "basis": "x",
            "code": None, "stage": None, "evidence_lost": lost, "skipped": list(skipped)}


def design_example():
    """400 answerable questions: the worked example of the design (part 1.5)."""
    losses = [("CHUNKING_SPLIT", 12), ("RETRIEVAL_MISS", 78), ("RERANK_DROP", 9),
              ("CONTEXT_DROP", 3)]
    records = [record(0, lost=code, outcome=False) for code, count in losses
               for _ in range(count)]
    records += [record(0, outcome=False) for _ in range(36)]      # wrong answer, evidence ok
    records += [record(0, outcome=True) for _ in range(262)]
    return [dict(item, id=f"q{number}") for number, item in enumerate(records)]


def test_the_design_example_gives_its_rates_and_priorities():
    rows = {row["stage"]: row for row in build_funnel(design_example())}

    assert [rows[name]["enter"] for name in
            ("chunking", "retrieval", "reranking", "augmentation", "generation")] == \
        [400, 388, 310, 301, 298]
    assert rows["generation"]["pass"] == 262
    assert rows["chunking"]["rate"] == pytest.approx(0.97)
    assert rows["retrieval"]["rate"] == pytest.approx(0.80, abs=0.002)
    assert rows["reranking"]["rate"] == pytest.approx(0.97, abs=0.002)
    assert rows["augmentation"]["rate"] == pytest.approx(0.99, abs=0.002)
    assert rows["generation"]["rate"] == pytest.approx(0.88, abs=0.002)
    # a perfect retriever lifts 0.655 to 0.82; a perfect generator to 0.74
    assert rows["retrieval"]["if_perfect"] == pytest.approx(0.82, abs=0.005)
    assert rows["generation"]["if_perfect"] == pytest.approx(0.74, abs=0.01)
    # retrieval is the largest single loss: 78 of the 138 lost questions
    assert rows["retrieval"]["lost"] == 78
    assert sum(row["lost"] for row in rows.values()) == 138


def test_the_rates_multiply_to_the_success_rate():
    rows = build_funnel(design_example())
    product = 1.0
    for row in rows:
        product *= row["rate"]
    assert product == pytest.approx(262 / 400)


def test_unanswerable_questions_are_not_in_the_funnel():
    rows = build_funnel([record(1), record(2, answerable=False, outcome=False)])
    assert all(row["enter"] == 1 for row in rows)


def test_a_stage_without_data_is_left_out_and_its_questions_pass_through():
    records = [record(1, skipped=["reranking", "augmentation"]),
               record(2, lost="RETRIEVAL_MISS", outcome=False,
                      skipped=["reranking", "augmentation"])]
    stages = [row["stage"] for row in build_funnel(records)]
    assert stages == ["chunking", "retrieval", "generation"]


def test_unchecked_counts_the_questions_a_stage_had_no_data_for():
    records = [record(1), record(2, skipped=["chunking"]), record(3, skipped=["chunking"])]
    first = build_funnel(records)[0]
    assert (first["stage"], first["enter"], first["unchecked"]) == ("chunking", 1, 2)


def test_correct_anyway_counts_lost_evidence_that_still_gave_a_right_answer():
    records = [record(1, lost="RETRIEVAL_MISS", outcome=True),
               record(2, lost="RETRIEVAL_MISS", outcome=False), record(3)]
    row = next(row for row in build_funnel(records) if row["stage"] == "retrieval")
    assert (row["lost"], row["correct_anyway"]) == (2, 1)


def test_questions_with_an_unknown_outcome_are_not_counted_as_right_or_wrong():
    rows = build_funnel([record(1), record(2, outcome=None), record(3, outcome=False)])
    generation = rows[-1]
    assert (generation["enter"], generation["pass"], generation["unchecked"]) == (2, 1, 1)


def test_an_empty_or_all_unanswerable_run_gives_no_rows():
    assert build_funnel([]) == []
    assert build_funnel([record(1, answerable=False)]) == []


# ---- the outcome rule ----

def test_task_success_label_wins():
    assert answer_outcome({"task_success": False, "answer": "x"}, {"answer_f1": 1.0}) == \
        (False, "task_success")


def test_unanswerable_is_right_only_when_the_system_declined():
    assert answer_outcome({"answerable": False, "abstained": True}, {}) == (True, "abstained")
    assert answer_outcome({"answerable": False, "abstained": False}, {}) == (False, "abstained")
    assert answer_outcome({"answerable": False}, {}) == (None, None)


def test_required_facts_decide_before_answer_f1():
    query = {"answer": "x"}
    assert answer_outcome(query, {"required_fact_coverage": 1.0, "answer_f1": 0.1}) == \
        (True, "required_facts")
    assert answer_outcome(query, {"required_fact_coverage": 0.5, "answer_f1": 0.9}) == \
        (False, "required_facts")


def test_answer_f1_threshold_is_half():
    query = {"answer": "x"}
    assert answer_outcome(query, {"answer_f1": 0.5}) == (True, "answer_f1")
    assert answer_outcome(query, {"answer_f1": 0.49}) == (False, "answer_f1")


def test_no_answer_or_no_reference_means_unknown():
    assert answer_outcome({"id": "q"}, {}) == (None, None)
    assert answer_outcome({"answer": "x"}, {}) == (None, None)
