"""
Fault injection: break one stage of a healthy pipeline and check the diagnosis names it.

This is the acceptance test of the failure attribution. The pipeline (tests/fault_pipeline.py)
is healthy until one stage is broken; the most common failure code must then be one of
that stage, and no code may blame a stage upstream of the broken one.
"""

from collections import Counter
from functools import lru_cache

import pytest
from fault_pipeline import FAULTS, run_pipeline

from rag_titan.evaluation import RAGEvaluator
from rag_titan.evaluation.analysis.attribution import CODE_STAGES, attribute_failures
from rag_titan.evaluation.analysis.funnel import build_funnel

K = 5
ORDER = ["chunking", "embedding", "retrieval", "reranking", "augmentation", "generation"]

# fault -> the codes that are allowed to be the most common one
EXPECTED = {
    "small_chunks": {"CHUNKING_SPLIT"},
    "random_embeddings": {"EMBEDDING_MISS"},
    "random_retrieval": {"RETRIEVAL_MISS", "RETRIEVAL_PARTIAL"},
    "single_shot": {"RETRIEVAL_MISS", "RETRIEVAL_PARTIAL"},
    "reverse_rerank": {"RERANK_DROP"},
    "truncated_context": {"CONTEXT_DROP"},
    "ignores_context": {"HALLUCINATION", "WRONG_ANSWER"},
    "always_refuses": {"OVER_REFUSAL"},
    "never_abstains": {"FALSE_ANSWER"},
}


@lru_cache(maxsize=None)
def diagnose(fault):
    """Run the pipeline with one fault; return (records, funnel rows)."""
    data = run_pipeline(fault)
    report = RAGEvaluator(k=K).evaluate(**data)
    records = attribute_failures(report, data, k=K)
    return records, build_funnel(records)


def codes(fault):
    """Counter of the failure codes of one fault."""
    return Counter(record["code"] for record in diagnose(fault)[0] if record["code"])


def test_a_healthy_pipeline_has_no_failures():
    records, rows = diagnose("healthy")
    assert not codes("healthy")
    assert all(record["outcome"] is True for record in records)
    assert all(row["rate"] == 1.0 for row in rows)


@pytest.mark.parametrize("fault", sorted(EXPECTED))
def test_the_most_common_code_is_the_one_of_the_broken_stage(fault):
    found = codes(fault)
    assert found, f"{fault}: nothing failed"
    assert found.most_common(1)[0][0] in EXPECTED[fault], f"{fault}: {dict(found)}"


@pytest.mark.parametrize("fault", sorted(EXPECTED))
def test_no_code_blames_a_stage_before_the_broken_one(fault):
    first = min(ORDER.index(CODE_STAGES[code]) for code in EXPECTED[fault])
    for code in codes(fault):
        assert ORDER.index(CODE_STAGES[code]) >= first, f"{fault}: {dict(codes(fault))}"


@pytest.mark.parametrize("fault", sorted(EXPECTED))
def test_the_broken_stage_has_the_lowest_funnel_rate(fault):
    rows = {row["stage"]: row for row in diagnose(fault)[1]}
    if fault == "never_abstains":
        # it only fails questions the documents cannot answer, which the funnel leaves out
        assert all(row["rate"] == 1.0 for row in rows.values())
        return
    stage = CODE_STAGES[codes(fault).most_common(1)[0][0]]
    stage = "retrieval" if stage == "embedding" else stage
    worst = min((row for row in rows.values() if row["rate"] is not None),
                key=lambda row: row["rate"])
    assert worst["stage"] == stage, {name: row["rate"] for name, row in rows.items()}


def test_every_fault_is_in_the_list_and_has_an_expected_code():
    assert set(FAULTS) == set(EXPECTED) | {"healthy"}


def test_the_diagnosis_is_repeatable():
    first = run_pipeline("random_embeddings")["embeddings"]["vectors"]
    assert run_pipeline("random_embeddings")["embeddings"]["vectors"] == first
