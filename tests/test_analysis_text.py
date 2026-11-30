"""Tests for the text summary and the Markdown sections of an analysis."""

import pytest
from fault_pipeline import corpus, golden, many_golden, run_pipeline

from rag_titan.evaluation import RAGEvaluator, analyze
from rag_titan.evaluation.reports import to_markdown

FACTS = corpus()[1]


def make(fault, records=None, blind=()):
    """(report with its analysis, data) of one pipeline run."""
    records = records or golden(FACTS)
    data = run_pipeline(fault, records=records, blind=blind)
    report = RAGEvaluator(k=5).evaluate(**data)
    report["analysis"] = analyze(report, data, golden=records, k=5)
    return report, data


def test_the_summary_has_the_headline_the_funnel_and_the_cause():
    report, _ = make("reverse_rerank")
    lines = report["analysis"]["summary"].split("\n")

    assert lines[0].startswith("Overall 37 / 100 (Poor)  [36 to 37]")
    assert lines[1].startswith("Task success 0.17 [0.08 to 0.32]  (6 of 36)")
    assert "chunking 1.00 -> retrieval 1.00 -> reranking 0.00" in lines[4]
    assert "most lost at reranking: 30 of 30 lost questions" in lines[5]
    assert "RERANK_DROP: 30" in report["analysis"]["summary"]


def test_a_flagged_slice_is_named_with_what_to_try():
    report, _ = make("healthy", many_golden(FACTS), blind=("berlin.md",))
    summary = report["analysis"]["summary"]
    assert "Weakest areas" in summary
    assert "1. topic=Berlin office: 29 of 30 fail as RETRIEVAL_MISS" in summary
    assert "try: check that the documents of this topic were parsed and indexed" in summary
    assert "rag-titan index --files" in summary


def test_unanswerable_questions_answered_anyway_are_called_out():
    report, _ = make("never_abstains")
    assert "Unanswerable questions: 6 of 6 answered anyway (FALSE_ANSWER)" in \
        report["analysis"]["summary"]


def test_a_pipeline_with_no_failures_says_so_and_has_no_weak_area():
    report, _ = make("healthy")
    summary = report["analysis"]["summary"]
    assert "No question failed." in summary and "Weakest areas" not in summary
    assert "most lost" not in summary


def test_caveats_say_word_matching_missing_stages_and_unchecked_labels():
    queries = [{"id": f"q{n}", "text": "?", "answer": "14", "expected_answer": "14",
                "required_facts": ["14"]} for n in range(3)]
    report = RAGEvaluator(k=3).evaluate(queries=queries)
    summary = analyze(report, {"queries": queries}, golden=[
        {"id": f"q{n}", "question": "?"} for n in range(3)], k=3)["summary"]

    assert "decided by word matching for 3 of 3 questions (no judge model)" in summary
    assert "Not checked, the pipeline gave no data: context, chunking, reranking, " \
           "retrieval." in summary
    assert "Only 0 of 3 golden questions were checked by a person" in summary


def test_a_label_someone_checked_is_not_a_caveat():
    records = [dict(r, validated=True) for r in golden(FACTS)]
    report, _ = make("healthy", records)
    assert "checked by a person" not in report["analysis"]["summary"]


def test_the_summary_is_plain_ascii_so_every_terminal_can_print_it():
    for fault in ("healthy", "reverse_rerank", "never_abstains"):
        report, _ = make(fault)
        report["analysis"]["summary"].encode("ascii")


# ---- Markdown ----

def test_the_markdown_report_gets_every_section_when_there_is_an_analysis():
    report, _ = make("healthy", many_golden(FACTS), blind=("berlin.md",))
    text = to_markdown(report)
    for heading in ("## Summary", "## Confidence", "## Where answers are lost", "## By topic",
                    "## Weakest areas", "## Failed questions by cause",
                    "## Label and method caveats", "## Executive scorecard"):
        assert heading in text, heading
    assert "| topic=Berlin office | RETRIEVAL_MISS |" in text
    assert "| Task success |" in text and "| Overall score | | [" in text


def test_failed_questions_show_what_was_asked_expected_and_answered():
    report, _ = make("reverse_rerank")
    text = to_markdown(report)
    assert "### RERANK_DROP (30)" in text
    assert "- `s0`: What is the vacation days for Berlin office?" in text
    assert "  - expected: The vacation days for Berlin office is 14 days." in text
    assert "  - answered: I could not find that in the documents." in text
    assert "  - evidence: The vacation days for Berlin office is 14 days." in text
    assert "... and 25 more (see the JSON report)" in text
    assert "## Queries to look at" not in text           # the analysis lists failures by cause


def test_a_small_slice_is_marked_and_answerable_has_readable_names():
    report, _ = make("reverse_rerank")
    text = to_markdown(report)
    assert "## Can the documents answer the question?" in text
    assert "| no (the right reply is to decline)" in text and "(under 30: not ranked)" in text


def test_a_report_without_analysis_keeps_its_failure_section():
    report, _ = make("reverse_rerank")
    del report["analysis"]
    text = to_markdown(report)
    assert "## Queries to look at" in text and "## Summary" not in text


def test_every_quoted_value_is_cut_to_a_short_line():
    records = golden(FACTS)
    records[0] = dict(records[0], question="word " * 200)
    report, _ = make("reverse_rerank", records)
    first = next(f for f in report["analysis"]["failures"] if f["id"] == "s0")
    assert len(first["question"]) == 160 and first["question"].endswith("...")


@pytest.mark.parametrize("fault", ["small_chunks", "random_embeddings", "single_shot"])
def test_markdown_never_crashes_on_a_faulty_pipeline(fault):
    report, _ = make(fault)
    assert to_markdown(report).startswith("# RAG Pipeline Evaluation")


def test_up_to_three_weakest_areas_are_listed_in_order_of_excess():
    report, _ = make("healthy", many_golden(FACTS), blind=("berlin.md", "paris.md", "rome.md",
                                                           "oslo.md"))
    summary = report["analysis"]["summary"]
    listed = [line.split(". ", 1)[1].split(":")[0] for line in summary.split("\n")
              if line.startswith("  ") and line[2:3].isdigit()]
    assert len(listed) == 3 and len(report["analysis"]["weakness_map"]) == 4
    assert listed == [cell["slice"] for cell in report["analysis"]["weakness_map"][:3]]


def test_a_failed_question_shows_at_most_two_evidence_quotes():
    queries = [{"id": "q", "text": "?", "expected_chunk_ids": ["c1"], "retrieved_ids": ["c9"],
                "expected_evidence": ["first", "second", "third"]}]
    report = RAGEvaluator(k=3).evaluate(queries=queries)
    failure = analyze(report, {"queries": queries}, k=3)["failures"][0]
    assert failure["evidence"] == ["first", "second"]


def test_stages_that_do_not_depend_on_the_questions_say_so_in_the_confidence_table():
    report, _ = make("healthy")
    text = to_markdown(report)
    assert "| Score of chunking | | does not depend on the questions |" in text
    assert "Score of end to end" in text and "end_to_end |" not in text.split("## Confidence")[1]


def test_no_line_of_the_summary_is_wider_than_the_terminal_width():
    from rag_titan.evaluation.analysis.text import WIDTH
    report, _ = make("healthy", many_golden(FACTS), blind=("berlin.md",))
    lines = report["analysis"]["summary"].split("\n")
    assert max(len(line) for line in lines) <= WIDTH
    tip = next(i for i, line in enumerate(lines) if line.lstrip().startswith("try:"))
    assert lines[tip + 1].startswith(" " * 11)          # the continuation is indented under it
