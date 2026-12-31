"""
Why did each question fail? One failure code per failed question.

    records = attribute_failures(report, data, k=5)
    for record in records:
        print(record["id"], record["code"])        # e.g. g-000184 RETRIEVAL_PARTIAL

The question is followed through the pipeline and stops at the first stage that lost
its evidence. A stage the pipeline did not report is skipped and listed in "skipped":
the code is then coarser, never a guess. No model is called: the checks read the
chunk ids, offsets and answers already in the query records.

Codes, in pipeline order:
    CHUNKING_SPLIT     a chunk boundary cut the evidence
    EMBEDDING_MISS     even an exact vector search does not find it
    RETRIEVAL_MISS     findable, but the retriever did not return it
    RETRIEVAL_PARTIAL  some of the needed evidence was found, not all
    RERANK_DROP        retrieved, then pushed out by the reranker
    CONTEXT_DROP       reranked, but not packed into the context
    OVER_REFUSAL       the evidence was in the context and the system declined
    FORBIDDEN_CLAIM    the answer makes a claim its golden question forbids
    HALLUCINATION      the answer states something the context does not support
    INCOMPLETE         some of the required facts are in the answer, not all
    WRONG_ANSWER       the evidence was there and the answer is still wrong
    FALSE_ANSWER       a question the documents cannot answer was answered
"""

from rag_titan.evaluation.analysis.evidence import evidence_groups, trace_evidence
from rag_titan.evaluation.analysis.exact_search import exact_top_ids
from rag_titan.evaluation.analysis.outcome import answer_outcome
from rag_titan.evaluation.stages.spans import as_documents, normalize_chunks

# code -> the stage it blames, in pipeline order
CODE_STAGES = {
    "CHUNKING_SPLIT": "chunking", "EMBEDDING_MISS": "embedding",
    "RETRIEVAL_MISS": "retrieval", "RETRIEVAL_PARTIAL": "retrieval",
    "RERANK_DROP": "reranking", "CONTEXT_DROP": "augmentation",
    "OVER_REFUSAL": "generation", "FORBIDDEN_CLAIM": "generation", "HALLUCINATION": "generation",
    "INCOMPLETE": "generation", "WRONG_ANSWER": "generation", "FALSE_ANSWER": "generation",
}


def attribute_failures(report, data, k=5, complete_chunks=True):
    """
    Return one record per query: {"id", "answerable", "outcome", "basis", "code", "stage",
    "evidence_lost", "skipped"}.

    "code" is None when the question did not fail. "evidence_lost" is the code of the first
    stage that lost the evidence, even when the answer was right anyway. "skipped" lists
    the stages the pipeline gave no data for.

    Args:
        report: a report from RAGEvaluator.
        data: the input given to RAGEvaluator ("queries", "chunks", "documents" or
            "document_text", and "embeddings" when you have them).
        k: how many retrieved results count (the k of the evaluation).
        complete_chunks: False when data["chunks"] holds only the chunks the pipeline
            returned (evaluate_any() of an outside system): whether a boundary cut the
            evidence cannot be told then, so the chunking check is skipped.
    """
    documents = as_documents(data.get("document_text"), data.get("documents"))
    items, _ = normalize_chunks(data.get("chunks") or [], documents)
    exact = exact_top_ids(data.get("embeddings"), k)
    scores = {row["query_id"]: row for row in _generation_rows(report)}

    records = []
    for query in data.get("queries") or []:
        found = evidence_groups(query, items, documents)
        if not complete_chunks:
            found["whole"] = None
        trace = trace_evidence(query, found, k)
        records.append(attribute_question(query, found, trace, scores.get(query["id"], {}),
                                          exact.get(query["id"])))
    return records


def attribute_question(query, found, trace, scores, exact_ids=None):
    """Return the record of one question (see attribute_failures)."""
    outcome, basis = answer_outcome(query, scores)
    answerable = query.get("answerable") is not False
    lost = _evidence_code(trace, found["groups"], exact_ids) if answerable else None

    if not answerable:
        code = "FALSE_ANSWER" if outcome is False else None
    elif outcome is False:
        code = lost or _answer_code(query, scores)
    else:
        code = lost if outcome is None else None
    return {"id": query["id"], "answerable": answerable, "outcome": outcome, "basis": basis,
            "code": code, "stage": CODE_STAGES.get(code), "evidence_lost": lost,
            "skipped": [stage for stage, value in trace.items() if value is None]
            if answerable else []}


def _evidence_code(trace, groups, exact_ids):
    """Return the code of the first stage that lost the evidence, or None."""
    if not groups:
        return None
    if trace["chunking"] is False:
        return "CHUNKING_SPLIT"
    if trace["retrieval"] == "none":
        searched = exact_ids is not None
        found_by_exact = searched and any(group & exact_ids for group in groups)
        return "EMBEDDING_MISS" if searched and not found_by_exact else "RETRIEVAL_MISS"
    if trace["retrieval"] == "some":
        return "RETRIEVAL_PARTIAL"
    if trace["reranking"] is False:
        return "RERANK_DROP"
    if trace["augmentation"] is False:
        return "CONTEXT_DROP"
    return None


def _answer_code(query, scores):
    """Return the code for a wrong answer whose evidence reached the model (or is unknown)."""
    if query.get("abstained") is True:
        return "OVER_REFUSAL"
    if scores.get("forbidden_claims_found"):
        return "FORBIDDEN_CLAIM"
    claims = query.get("verified_claims") or []
    unsupported = any(claim.get("supported") is False for claim in claims)
    if unsupported or (scores.get("unsupported_number_rate") or 0) > 0:
        return "HALLUCINATION"
    coverage = scores.get("required_fact_coverage")
    if coverage is not None and 0 < coverage < 1:     # some facts right, some missing
        return "INCOMPLETE"
    return "WRONG_ANSWER"


def _generation_rows(report):
    """Return the per-query generation scores of a report, or [] when not evaluated."""
    result = report.get("generation")
    return (result or {}).get("per_query") or []
