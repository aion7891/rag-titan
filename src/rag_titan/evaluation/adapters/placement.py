"""
Place the text a RAG returned in the documents, and add stand-in gold chunks.

    placed, warnings = place_texts(registry.chunk_list(), documents)
    placed += stand_in_gold(golden, placed, documents)

A returned passage is found in its document ("doc_id"), or else in any document. Spacing and
line breaks may differ from the document (frameworks often tidy them); the words must not.
The chunk then takes its words from the document at that place, so offsets are exact.

An outside RAG only shows the chunks it returned. When no returned chunk holds a piece of
gold evidence, that evidence itself becomes a stand-in gold chunk (id "gold:<doc>:<start>-
<end>"). Without it a missed question would have no gold chunk at all, and its recall would
be "not measured" instead of 0.
"""

import re

from rag_titan.evaluation.golden_evidence import scored_spans
from rag_titan.evaluation.stages.spans import evidence_spans


def locate(text, document):
    """Return (start, end) of the text in the document, spacing aside, or None."""
    start = document.find(text)
    if start >= 0:
        return start, start + len(text)
    words = text.split()
    if not words:
        return None
    match = re.search(r"\s+".join(re.escape(word) for word in words), document)
    return (match.start(), match.end()) if match else None


def place_texts(chunks, documents):
    """
    Return (placed chunks with "doc_id", "start", "end" and the document's text, warnings).

    Args:
        chunks: {"id", "text", "doc_id"} dicts (text or doc_id may be None).
        documents: {doc_id: text}.
    """
    placed, warnings = [], []
    for chunk in chunks:
        if chunk["text"] is None:
            warnings.append(f"{chunk['id']}: only an id came back, no text: it cannot be "
                            "placed in the documents")
            continue
        found, note = _find(chunk, documents)
        if note:
            warnings.append(f"{chunk['id']}: {note}")
        if found:
            doc_id, start, end = found
            placed.append({"id": chunk["id"], "doc_id": doc_id, "start": start, "end": end,
                           "text": documents[doc_id][start:end]})
    return placed, warnings


def _find(chunk, documents):
    """Return ((doc_id, start, end) or None, a note or None) for one chunk."""
    doc_id = chunk["doc_id"]
    if doc_id is not None:
        if doc_id not in documents:
            return None, f"its document {doc_id!r} is not among the documents"
        span = locate(chunk["text"], documents[doc_id])
        return ((doc_id, *span), None) if span else (None, f"its text is not in {doc_id!r}")

    hits = [(name, *span) for name in sorted(documents)
            for span in [locate(chunk["text"], documents[name])] if span]
    if not hits:
        return None, "its text is not in any document: it counts as not gold"
    note = None if len(hits) == 1 else (f"its text is in {len(hits)} documents; the first, "
                                        f"{hits[0][0]!r}, is used (give its doc_id)")
    return hits[0], note


def stand_in_gold(golden, placed, documents):
    """
    Return a chunk for each piece of gold evidence that no placed chunk overlaps.

    Alternative and related evidence get one too, so a graded score knows the best possible
    list even when the system never returned those passages.
    """
    extra, seen = [], set()
    for record in golden:
        if record.get("answerable") is False or "expected_chunk_ids" in record \
                or "relevance" in record or not record.get("expected_evidence"):
            continue
        try:
            spans = evidence_spans(record["expected_evidence"], documents) + scored_spans(
                record, documents)
        except ValueError as error:
            raise ValueError(f"Question {record['id']!r}: {error}")
        for span in spans:
            if span not in seen and not any(_overlaps(chunk, span) for chunk in placed + extra):
                doc_id, start, end = span
                extra.append({"id": f"gold:{doc_id}:{start}-{end}", "doc_id": doc_id,
                              "start": start, "end": end, "text": documents[doc_id][start:end]})
            seen.add(span)
    return extra


def _overlaps(chunk, span):
    """Return True when the chunk shares at least one character with the span."""
    doc_id, start, end = span
    return chunk["doc_id"] == doc_id and chunk["start"] < end and chunk["end"] > start
