"""Tests for fact variants and forbidden claims: checks, scores, failure code and release gate."""

import pytest

from rag_titan.evaluation import RAGEvaluator, ScoreAggregator, build_dataset, check_golden
from rag_titan.evaluation.analysis.analyzer import analyze
from rag_titan.evaluation.analysis.outcome import answer_outcome
from rag_titan.evaluation.critical import gate_blocks
from rag_titan.evaluation.golden import load_golden
from rag_titan.evaluation.reports.failures import failed_queries
from rag_titan.evaluation.stages.answer_metrics import (
    forbidden_claims_found,
    required_fact_coverage,
)
from rag_titan.evaluation.stages.generation import GenerationEvaluator

QUOTE = "A lost laptop must be reported within 24 hours."


def record(**extra):
    """A golden question about reporting a lost laptop, with the given changes."""
    base = {"id": "g1", "question": "How soon must a lost laptop be reported?",
            "expected_answer": QUOTE, "expected_evidence": [QUOTE],
            "required_facts": ["24 hours"]}
    base.update(extra)
    return base


def query(answer, **extra):
    """A query of the RAG's answer to that question, with gold chunk c1 found."""
    base = dict(record(**extra), answer=answer, expected_chunk_ids=["c1"],
                retrieved_ids=["c1"], reranked_ids=["c1"], context_ids=["c1"])
    base.pop("expected_evidence")
    return base


@pytest.mark.parametrize("extra, words", [
    ({"fact_variants": ["one day"]}, "must be a dict"),
    ({"fact_variants": {"48 hours": ["two days"]}}, "not one of its required_facts"),
    ({"fact_variants": {"24 hours": "one day"}}, "must be a list of texts"),
    ({"fact_variants": {"24 hours": ["one day", " "]}}, "must be a list of texts"),
    ({"forbidden_claims": "48 hours"}, "'forbidden_claims' must be a list of texts"),
    ({"forbidden_claims": ["48 hours", 48]}, "'forbidden_claims' must be a list of texts"),
])
def test_wrong_answer_keys_stop_loading_with_the_question_named(extra, words):
    with pytest.raises(ValueError, match="Question 'g1'.*" + words):
        load_golden([record(**extra)])


def test_good_answer_keys_load_and_old_records_are_unchanged():
    keys = {"fact_variants": {"24 hours": ["one day"]}, "forbidden_claims": ["48 hours"]}
    assert load_golden([record(**keys)])[0]["forbidden_claims"] == ["48 hours"]
    assert load_golden([record()]) == [record()]


def test_a_variant_covers_its_fact_as_whole_words():
    variants = {"24 hours": ["one day", "twenty-four hours"]}
    assert required_fact_coverage("Within one day.", ["24 hours"]) == 0.0
    assert required_fact_coverage("Within one day.", ["24 hours"], variants) == 1.0
    assert required_fact_coverage("Within ONE DAY.", ["24 hours"], variants) == 1.0
    assert required_fact_coverage("Within one daylight.", ["24 hours"], variants) == 0.0
    # a variant counts only for its own fact
    assert required_fact_coverage("one day", ["24 hours", "manager"], variants) == 0.5


def test_forbidden_claims_are_found_as_whole_words():
    claims = ["48 hours", "no need to report"]
    assert forbidden_claims_found("Report it within 48 hours.", claims) == ["48 hours"]
    assert forbidden_claims_found("Report it within 148 hours.", claims) == []
    assert forbidden_claims_found("There is NO NEED TO REPORT it.", claims) == [
        "no need to report"]
    assert forbidden_claims_found("Within 24 hours.", None) == []


def test_generation_scores_forbidden_claims_only_when_they_are_listed():
    queries = [query("Within 48 hours.", id="a", forbidden_claims=["48 hours", "a week"]),
               query("Within 24 hours.", id="b", forbidden_claims=["48 hours"]),
               query("Within 24 hours.", id="c")]
    result = GenerationEvaluator().evaluate(queries)
    rows = {row["query_id"]: row for row in result["per_query"]}
    assert rows["a"]["forbidden_claims_found"] == ["48 hours"]
    assert rows["a"]["forbidden_claim_rate"] == 0.5 and rows["b"]["forbidden_claim_rate"] == 0
    assert "forbidden_claim_rate" not in rows["c"]
    assert result["summary"]["forbidden_claim_rate"] == 0.25     # the mean of a and b only

    old = GenerationEvaluator().evaluate([query("Within 24 hours.")])
    assert "forbidden_claim_rate" not in old["summary"]


def test_a_query_with_a_wrong_key_is_named_by_the_generation_stage():
    with pytest.raises(ValueError, match="Question 'g1'"):
        GenerationEvaluator().evaluate([query("x", forbidden_claims="48 hours")])


def test_a_forbidden_claim_fails_the_answer_unless_a_label_says_otherwise():
    found = {"forbidden_claims_found": ["48 hours"], "required_fact_coverage": 1.0}
    assert answer_outcome({"answer": "x"}, found) == (False, "forbidden_claims")
    assert answer_outcome({"answer": "x", "task_success": True}, found) == (True, "task_success")
    assert answer_outcome({"answer": "x"}, {"forbidden_claims_found": [],
                                            "required_fact_coverage": 1.0})[0] is True


def evaluate(queries):
    """Evaluate the queries and analyze the report; return (report, analysis)."""
    data = {"queries": queries, "chunks": [{"id": "c1", "text": QUOTE}]}
    report = RAGEvaluator(k=3).evaluate(**data)
    golden = [dict(record(id=item["id"]), critical=True) for item in queries]
    return report, analyze(report, data, golden=golden, k=3, resamples=100)


def test_forbidden_claim_is_the_failure_code_and_blocks_a_critical_question():
    both = "Within 24 hours, or 48 hours for old laptops."
    report, analysis = evaluate([query(both, forbidden_claims=["48 hours"])])
    assert [item["code"] for item in analysis["failures"]] == ["FORBIDDEN_CLAIM"]
    assert analysis["critical"]["failed"] == ["g1"] and gate_blocks(analysis["critical"])
    reasons = [item["reason"] for item in failed_queries(report)]
    assert "the answer makes a forbidden claim: '48 hours'" in reasons


def test_the_earliest_lost_evidence_still_comes_first():
    lost = dict(query("Within 48 hours.", forbidden_claims=["48 hours"]),
                retrieved_ids=["c9"], reranked_ids=["c9"], context_ids=["c9"])
    _, analysis = evaluate([lost])
    assert [item["code"] for item in analysis["failures"]] == ["RETRIEVAL_MISS"]


def test_the_scorecard_counts_forbidden_claims_only_when_measured():
    clean = RAGEvaluator().evaluate(queries=[query("Within 24 hours.")])
    keyed = RAGEvaluator().evaluate(queries=[query("Within 24 hours.",
                                                    forbidden_claims=["48 hours"])])
    wrong = RAGEvaluator().evaluate(queries=[query("Within 24 hours, not 48 hours.",
                                                    forbidden_claims=["48 hours"])])
    cards = [report["scorecard"]["stages"]["generation"] for report in (clean, keyed, wrong)]
    assert "forbidden_claim_rate" not in cards[0]["missing_metrics"]
    assert cards[1]["metrics_expected"] == cards[0]["metrics_expected"] + 1
    assert cards[1]["metric_breakdown"]["forbidden_claim_rate"]["normalized_score"] == 1.0
    assert cards[2]["metric_breakdown"]["forbidden_claim_rate"]["normalized_score"] == 0.0
    # its weight can be set like any other metric's
    scorer = ScoreAggregator(metric_weights={"generation": {"forbidden_claim_rate": 7}})
    weighted = RAGEvaluator(scorer=scorer).evaluate(queries=[query(
        "Within 24 hours.", forbidden_claims=["48 hours"])])
    breakdown = weighted["scorecard"]["stages"]["generation"]["metric_breakdown"]
    assert breakdown["forbidden_claim_rate"]["weight"] == 7


@pytest.mark.parametrize("extra, problem", [
    ({"forbidden_claims": ["within 24 hours"]}, "is in the expected_answer"),
    ({"expected_answer": "24 hours.", "forbidden_claims": ["lost laptop"]},
     "is in the gold evidence"),
    ({"forbidden_claims": ["24 HOURS"]}, "is also a required fact or a variant"),
    ({"fact_variants": {"24 hours": ["one day"]}, "forbidden_claims": ["One day"]},
     "is also a required fact or a variant"),
])
def test_check_golden_names_a_forbidden_claim_its_own_key_holds(extra, problem):
    problems = [item["problem"] for item in check_golden([record(**extra)])["problems"]]
    assert len(problems) == 1 and problem in problems[0]


def test_check_golden_reads_a_span_without_quote_in_the_documents():
    documents = {"it.md": "Intro. " + QUOTE}
    span = {"doc_id": "it.md", "start": 7, "end": 7 + len(QUOTE)}
    keyed = record(expected_answer="24 hours.", expected_evidence=[span],
                   forbidden_claims=["lost laptop"])
    problems = check_golden([keyed], documents)["problems"]
    assert [item["problem"] for item in problems] == [
        "forbidden claim 'lost laptop' is in the gold evidence"]
    assert check_golden([record(forbidden_claims=["48 hours"])], documents)["problems"] == []


def test_build_dataset_copies_the_answer_keys_to_the_queries():
    keys = {"fact_variants": {"24 hours": ["one day"]}, "forbidden_claims": ["48 hours"],
            "validated": True}
    data = build_dataset(chunks=[{"id": "c1", "text": QUOTE, "doc_id": "it.md"}],
                         runs=[{"id": "g1", "answer": "Within one day."}],
                         golden=[record(**keys)], documents={"it.md": QUOTE})
    copied = data["queries"][0]
    assert copied["fact_variants"] == {"24 hours": ["one day"]}
    assert copied["forbidden_claims"] == ["48 hours"]
