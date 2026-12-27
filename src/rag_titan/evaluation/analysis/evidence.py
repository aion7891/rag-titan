"""
Follow the gold evidence of one question through the pipeline.

    groups = evidence_groups(query, items, documents)
    trace = trace_evidence(query, groups, k=5)

The gold evidence is split into **groups**: one group per piece of evidence the
answer needs, holding every chunk that contains that piece. A group is "kept" by
a stage when at least one of its chunks is in that stage's list. The trace says,
stage by stage, whether all groups were kept; None means the pipeline did not
report that stage, so nothing can be said about it. A question with other passages that
answer it ("alternative_chunk_ids") counts as kept when one alternative is kept instead.

Where the groups come from (the first that exists):
    "relevance"             the chunks with the highest grade, one group each
    "expected_evidence"     quotes or spans: the chunks that overlap each one
    "required_evidence_ids" file or page labels: the chunks of each label
    "expected_chunk_ids"    chunk ids you labelled: one group each
"""

from rag_titan.evaluation.metrics import matches_evidence
from rag_titan.evaluation.stages.queries import relevance_of
from rag_titan.evaluation.stages.spans import chunk_spans, evidence_spans, is_inside

# the stages that list chunk ids, in pipeline order: (stage, query key)
LISTS = [("retrieval", "retrieved_ids"), ("reranking", "reranked_ids"),
         ("augmentation", "context_ids")]


def evidence_groups(query, items, documents):
    """
    Return {"groups": [set of chunk ids, ...], "spans": [(doc_id, start, end), ...] or None,
    "whole": True when every gold span lies whole inside a chunk, False when one is cut,
    None when that cannot be told (no spans), "alternatives": [set of chunk ids of one
    alternative, ...]}.

    Args:
        query: a query dict with its gold labels.
        items: the chunks as normalize_chunks() returns them (with "start" and "end").
        documents: {doc_id: text}, or {} when the source text is not known.
    """
    alternatives = [set(ids) for ids in query.get("alternative_chunk_ids") or []]
    return {**_gold_groups(query, items, documents), "alternatives": alternatives}


def _gold_groups(query, items, documents):
    """The groups, spans and whole of evidence_groups(), from the gold labels alone."""
    if "relevance" in query:
        return {"groups": _grade_groups(query), "spans": None, "whole": None}

    spans = _gold_spans(query, items, documents)
    if spans is not None:
        groups = [{item["id"] for item in items if _overlaps(item, span)} for span in spans]
        return {"groups": groups, "spans": spans, "whole": spans_are_whole(spans, items)}

    if query.get("required_evidence_ids") and not query.get("expected_evidence"):
        return {"groups": _label_groups(query, items), "spans": None, "whole": None}
    ids = query.get("expected_chunk_ids") or []
    return {"groups": [{chunk_id} for chunk_id in ids], "spans": None, "whole": None}


def trace_evidence(query, found, k):
    """
    Return what each stage did with the evidence of one question.

    Returns a dict with:
        "chunking"      True when every gold span lies whole inside a chunk, None when unknown
        "retrieval"     "all", "some" or "none" of the groups are in the top k, or None
        "reranking"     True when every group is still in the reranked list, or None
        "augmentation"  True when every group is in the context, or None
    """
    groups = found["groups"]
    trace = {"chunking": found.get("whole"), "retrieval": None, "reranking": None,
             "augmentation": None}
    if not groups:
        return trace

    for stage, key in LISTS:
        if not isinstance(query.get(key), list):
            continue
        ids = set(query[key][:k] if stage == "retrieval" else query[key])
        kept = sum(bool(group & ids) for group in groups)
        answered = kept == len(groups) or any(way & ids for way in found.get("alternatives", []))
        if stage == "retrieval":
            trace[stage] = "all" if answered else "some" if kept else "none"
        else:
            trace[stage] = answered
    return trace


def spans_are_whole(spans, items):
    """Return True when every gold span lies completely inside one chunk, None if unknown."""
    if not spans or any(item["start"] is None for item in items):
        return None
    inside = chunk_spans(items)
    return all(is_inside(span, inside) for span in spans)


def _gold_spans(query, items, documents):
    """Return the gold spans of the query, or None when they cannot be found."""
    if not query.get("expected_evidence") or not documents or not items:
        return None
    if any(item["start"] is None for item in items):
        return None
    try:
        return evidence_spans(query["expected_evidence"], documents)
    except ValueError:
        return None


def _overlaps(item, span):
    """Return True when the chunk shares at least one character with the span."""
    doc_id, start, end = span
    return item["doc_id"] == doc_id and item["start"] < end and item["end"] > start


def _grade_groups(query):
    """One group for each chunk that has the best grade."""
    grades = relevance_of(query)
    best = max(grades.values(), default=0)
    return [{chunk_id} for chunk_id, grade in grades.items() if best > 0 and grade == best]


def _label_groups(query, items):
    """One group for each file or page label: the chunks that belong to it."""
    groups = []
    for label in query["required_evidence_ids"]:
        group = {item["id"] for item in items if matches_evidence(_label_view(item), label)}
        groups.append(group)
    return groups


def _label_view(item):
    """Return the chunk in the shape matches_evidence() reads."""
    pages = item.get("metadata", {}).get("page_numbers")
    return {"source": item.get("doc_id"), "page_numbers": pages}
