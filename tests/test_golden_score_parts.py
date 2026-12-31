"""Tests for the parts of the golden set score (C S V E R), readiness and warnings."""

from rag_titan.evaluation.brief import load_brief
from rag_titan.evaluation.golden_score.parts import capabilities, evidence, scenarios, trusted
from rag_titan.evaluation.golden_score.readiness import stage_readiness
from rag_titan.evaluation.golden_score.risks import covering_ids, risk_items, risks
from rag_titan.evaluation.golden_score.set_warnings import (
    near_duplicates,
    set_warnings,
    type_balance,
)
from rag_titan.evaluation.trust import record_fingerprint

DOCS = {"hr.md": "Employees get 25 days of annual leave. Refunds take 14 days."}


def record(number, task_type="fact", **extra):
    """A small valid golden record."""
    base = {"id": f"q{number}", "question": f"Question number {number} about leave?",
            "expected_answer": "Employees get 25 days of annual leave.",
            "expected_evidence": ["Employees get 25 days of annual leave."],
            "required_facts": ["25"], "task_type": task_type}
    base.update(extra)
    return base


def test_capabilities_count_types_with_two_questions():
    records = [record(1), record(2), record(3, "numeric"), record(4, "numeric"),
               record(5, "summary"), {"id": "q6", "question": "Unlabelled one?"}]
    part = capabilities(records)
    assert part["score"] == 2 / 8                                 # summary has only one
    assert "summary" in part["missing"] and "fact" not in part["missing"]
    assert "1 questions have no task_type" in part["detail"]
    unanswerable = [{"id": f"u{n}", "question": "Is there a gym?", "answerable": False}
                    for n in range(2)]
    assert "unanswerable" not in capabilities(unanswerable)["missing"]


def test_scenarios_are_the_slices_with_five_questions():
    records = [record(n, difficulty="easy") for n in range(5)] + [record(9, "numeric")]
    part = scenarios(records)
    # slices: task_type=fact (5), difficulty=easy (5), task_type=numeric (1)
    assert part["score"] == 2 / 3 and part["missing"] == ["task_type=numeric (1)"]
    assert "0 have 30" in part["detail"]
    assert scenarios([{"id": "q1", "question": "Plain?"}])["score"] is None


def test_trusted_counts_judge_passes_and_people_only():
    passed = record(1)
    passed["validation"] = {"judge": {"status": "pass", "record": record_fingerprint(passed)}}
    stale = record(2)
    stale["validation"] = {"judge": {"status": "pass", "record": "an older one"}}
    auto = record(3, validation={"method": "auto", "confidence": 0.99})
    person = record(4, validated=True)
    part = trusted([passed, stale, auto, person])
    assert part["score"] == 0.5 and part["missing"] == ["q2", "q3"]


def test_evidence_checks_quotes_only_with_documents():
    moved = record(2, expected_evidence=["Employees get 30 days of annual leave."])
    no_answer = record(3, expected_answer="")
    assert evidence([record(1), moved, no_answer])["score"] == 2 / 3
    with_docs = evidence([record(1), moved, no_answer], DOCS)
    assert with_docs["score"] == 1 / 3 and with_docs["missing"][0].startswith("q2: quote")
    assert "not checked" not in with_docs["detail"]


def test_risks_are_split_and_matched_by_words():
    brief = load_brief("Risks: wrong refund days; incorrect leave and made up bonus rules")
    assert risk_items(brief) == ["wrong refund days", "incorrect leave", "made up bonus rules"]
    records = [record(1), record(2, question="How long do refunds take?",
                                  expected_answer="Refunds take 14 days.", required_facts=[])]
    part = risks(records, brief)
    assert part["score"] == 2 / 3 and part["missing"] == ["made up bonus rules"]
    assert covering_ids(records, "wrong refund days") == ["q2"]
    assert covering_ids(records, "refund days for printers") == []      # every word is needed
    assert risks(records, None)["score"] is None
    assert risks(records, load_brief("Who asks: new staff"))["score"] is None


def test_number_risks_match_a_fact_with_a_digit():
    brief = load_brief("Risks:\n- wrong numbers\n- missing amounts")
    assert risk_items(brief) == ["wrong numbers", "missing amounts"]
    assert risks([record(1)], brief)["score"] == 1.0
    no_digit = record(1, question="How much annual leave?", required_facts=["annual leave"])
    assert risks([no_digit], brief)["score"] == 0.0


def test_readiness_says_ready_thin_or_missing():
    records = [record(n) for n in range(5)] + [record(9, "multi_hop", hops=2)]
    records.append({"id": "u1", "question": "Is there a gym?", "answerable": False})
    rows = {row["stage"]: row for row in stage_readiness(records)}
    assert rows["chunking"]["status"] == "ready" and rows["chunking"]["count"] == 6
    assert rows["unanswerable"]["status"] == "thin" and "answerable" in rows["unanswerable"]["note"]
    assert rows["multi_hop"]["count"] == 1
    assert rows["multi_hop"]["note"].startswith("1 question whose answer")    # not "questions"
    only_ids = [{"id": "q1", "question": "Leave?", "expected_chunk_ids": ["c1"]}]
    rows = {row["stage"]: row for row in stage_readiness(only_ids)}
    assert rows["chunking"]["status"] == "missing" and rows["retrieval"]["count"] == 1


def test_near_duplicates_skip_rewrites_and_other_evidence():
    first = record(1, question="How many days of annual leave do employees get?")
    same = record(2, question="How many days of annual leave do employees get?")
    rewrite = record(3, question="How many days annual leave employees get",
                     provenance={"variant_of": "q1"})
    other = record(4, question="How many days of annual leave do employees get?",
                   expected_evidence=["Refunds take 14 days."])
    # q2 ~ q3 counts: q3 is a rewrite of q1, not of q2
    assert near_duplicates([first, same, rewrite, other]) == [("q1", "q2"), ("q2", "q3")]
    assert "1 near-duplicate question pairs: q1 ~ q2" in set_warnings([first, same])[0]


def test_type_balance_is_one_when_even_and_warns_when_low():
    assert type_balance([record(1), record(2, "numeric")]) == 1.0
    assert type_balance([record(1)]) == 0.0
    assert type_balance([{"id": "q1", "question": "Plain?"}]) is None
    skewed = [record(n) for n in range(20)] + [record(99, "numeric")]
    assert any("type balance" in line for line in set_warnings(skewed))
