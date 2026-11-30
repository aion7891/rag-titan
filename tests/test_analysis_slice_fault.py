"""
A fault that hits only one kind of question: the weakness map must flag that slice, and only it.

Berlin's document is hidden from the retriever. All 240 questions are single facts, 30 for
each of 8 offices; only the 30 about Berlin can fail.
"""

from fault_pipeline import corpus, many_golden, run_pipeline

from rag_titan.evaluation import RAGEvaluator
from rag_titan.evaluation.analysis import analyze

RECORDS = many_golden(corpus()[1])


def analysis_of(blind=()):
    data = run_pipeline("healthy", records=RECORDS, blind=blind)
    report = RAGEvaluator(k=5).evaluate(**data)
    return analyze(report, data, golden=RECORDS, k=5)


def test_a_healthy_pipeline_flags_nothing():
    analysis = analysis_of()
    assert analysis["weakness_map"] == []
    assert analysis["questions"]["known"] == 240


def test_a_hidden_document_flags_its_topic_and_no_other():
    analysis = analysis_of(blind=("berlin.md",))
    cells = analysis["weakness_map"]

    assert [(c["slice"], c["code"]) for c in cells] == [
        ("topic=Berlin office", "RETRIEVAL_MISS")]
    assert cells[0]["count"] >= 25 and cells[0]["n"] == 30 and cells[0]["z"] > 10
    assert "hybrid" in cells[0]["try"]["rag_titan"]


def test_the_slice_table_shows_the_failing_topic_and_the_healthy_ones():
    topics = analysis_of(blind=("berlin.md",))["slices"]["topic"]
    assert topics["Berlin office"]["pass_rate"] == 0.0
    assert all(stats["pass_rate"] > 0.9 for name, stats in topics.items()
               if name != "Berlin office")
    assert all(stats["ranked"] for stats in topics.values())


def test_a_key_with_one_value_makes_no_slice():
    slices = analysis_of(blind=("berlin.md",))["slices"]
    assert "task_type" not in slices and "answerable" not in slices
