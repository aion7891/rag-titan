"""
The other evidence of a golden question: passages besides its own that matter for it.

    "alternative_evidence": [{"doc_id", "start", "end", "quote"}]    answer it the same way
    "related_evidence":     [{"doc_id", "start", "end"}]             on the topic, no answer
    "conflicting_evidence": [{"doc_id", "start", "end", "quote", "answer"}]
                                                                     answer it differently

The generator's check 4 finds them (verify/alternatives.py); you can also write them yourself.
Every key is optional, so old golden files load unchanged. A conflict means the documents
contradict each other: the question waits for a person, who keeps the right document as the
evidence. Scoring reads alternative_evidence as another way to find the answer, and
related_evidence as a lower grade.
"""

from rag_titan.evaluation.stages.spans import evidence_spans

EXTRA_EVIDENCE = ("alternative_evidence", "related_evidence", "conflicting_evidence")


def check_extra_evidence(record):
    """
    Raise a ValueError naming the question when an other-evidence key has a wrong shape.

    Args:
        record: a golden question; each key of EXTRA_EVIDENCE it has must be a list of
            {"doc_id", "start", "end"} spans (a "quote" is optional).
    """
    for key in EXTRA_EVIDENCE:
        if key not in record:
            continue
        items = record[key]
        if not isinstance(items, list) or not all(_is_span(item) for item in items):
            raise ValueError(f"Question {record['id']!r}: {key!r} must be a list of "
                             "{'doc_id', 'start', 'end'} spans")


def other_chunk_ids(record, chunks, documents, keys=("doc_id", "start", "end")):
    """
    Return the chunks of the other evidence: {"alternative_chunk_ids": [[ids of one
    alternative], ...], "related_chunk_ids": [ids]}, only the keys that have chunks.

    Each alternative is its own way to the answer, so it keeps its own list; scoring counts
    the question found when the gold chunks or one alternative's chunks are retrieved.

    Args:
        record: a golden question (or a query with its gold keys).
        chunks: chunk dicts with an "id" and the keys below.
        documents: {doc_id: text}, to check the spans.
        keys: the names of the chunk's document, start and end keys.
    """
    def overlapping(doc_id, start, end):
        source, first, last = keys
        return [chunk["id"] for chunk in chunks if chunk.get(source) == doc_id
                and chunk.get(first) is not None and chunk.get(last) is not None
                and chunk[first] < end and chunk[last] > start]

    found = {}
    alternatives = [_ids([span], overlapping) for span in
                    evidence_spans(record.get("alternative_evidence") or [], documents)]
    if any(alternatives):
        found["alternative_chunk_ids"] = [ids for ids in alternatives if ids]
    related = _ids(evidence_spans(record.get("related_evidence") or [], documents), overlapping)
    if related:
        found["related_chunk_ids"] = related
    return found


def scored_spans(record, documents):
    """The spans of the alternative and related evidence, as (doc_id, start, end)."""
    return evidence_spans([*(record.get("alternative_evidence") or []),
                           *(record.get("related_evidence") or [])], documents)


def _ids(spans, overlapping):
    """The ids of the chunks holding part of any of the spans, each once, in order."""
    ids = []
    for span in spans:
        ids += [chunk_id for chunk_id in overlapping(*span) if chunk_id not in ids]
    return ids


def extra_evidence_items(record):
    """Return (key, span) for every other-evidence span of the record."""
    return [(key, item) for key in EXTRA_EVIDENCE for item in record.get(key) or []]


def _is_span(item):
    """True for a dict with a text doc_id and whole-number start and end."""
    if not isinstance(item, dict) or not isinstance(item.get("doc_id"), str):
        return False
    return all(isinstance(item.get(key), int) and not isinstance(item.get(key), bool)
               for key in ("start", "end"))
