"""
An outside RAG's own chunks of the gold documents: the chunking stage, when it can give them.

    class MyRag(RagAdapter):
        def run(self, question): ...
        def chunks(self, doc_ids):              # only asked for the documents holding gold evidence
            return [{"id": c.id, "text": c.text, "doc_id": c.source}
                    for c in my_index.chunks(doc_ids)]

The chunks a RAG returned for its questions are only a few of its chunks, so they cannot say
whether a boundary cut the evidence. Its complete chunks of the gold documents can. When an
adapter gives them, the chunking stage is scored on those documents only (so coverage is not
measured on documents whose chunks were not given), and the returned passages are matched to
the system's own chunk ids by their words.
"""

from rag_titan.evaluation.adapters.items import ID_KEYS, check_items, words
from rag_titan.evaluation.adapters.placement import place_texts
from rag_titan.evaluation.stages.chunking import ChunkEvaluator
from rag_titan.evaluation.stages.spans import evidence_spans


def gold_documents(records, documents):
    """Return the ids of the documents that hold gold evidence."""
    found = set()
    for record in records:
        if record.get("expected_evidence") and record.get("answerable") is not False:
            found |= {doc_id for doc_id, _, _ in evidence_spans(record["expected_evidence"],
                                                                 documents)}
    return found


def own_chunks(adapter, gold, documents):
    """
    Return (the adapter's chunks of the gold documents, placed; warnings), or (None, []).

    Args:
        adapter: the RagAdapter; its chunks(doc_ids) is asked once, for the gold documents.
        gold: the ids of the documents that hold gold evidence.
        documents: {doc_id: text}.
    """
    returned = adapter.chunks(sorted(gold)) if gold else None
    if returned is None:
        return None, []
    items = check_items(returned, "chunks", "chunks()")
    missing = [item for item in items if item["id"] is None or item["text"] is None]
    if missing:
        raise ValueError("chunks() must give every chunk its 'id' and 'text'")
    placed, warnings = place_texts(items, documents)
    return [chunk for chunk in placed if chunk["doc_id"] in gold], warnings


def match_ids(runs, returned, own):
    """
    Point the returned passages at the system's own chunk ids when the words are the same.

    Args:
        runs: the run records (changed in place).
        returned: the chunks seen in the answers (ChunkRegistry.chunk_list()).
        own: the placed chunks of own_chunks().

    Returns:
        {returned id: own id} of the passages that were matched.
    """
    by_words = {words(chunk["text"]): chunk["id"] for chunk in own}
    matched = {chunk["id"]: by_words[words(chunk["text"])] for chunk in returned
               if chunk["text"] and words(chunk["text"]) in by_words}
    for run in runs:
        for key in ID_KEYS.values():
            if key in run:
                run[key] = [matched.get(chunk_id, chunk_id) for chunk_id in run[key]]
    return matched


def chunking_stage(own, records, documents, gold):
    """Score the system's chunks of the gold documents, with the evidence that must stay whole."""
    evidence, seen = [], set()
    for record in records:
        if record.get("answerable") is False:
            continue
        for item in record.get("expected_evidence") or []:
            item = _quote(item)
            key = repr(item)              # quotes and spans, each once
            if key not in seen:
                seen.add(key)
                evidence.append(item)
    texts = {doc_id: documents[doc_id] for doc_id in sorted(gold)}
    return ChunkEvaluator().evaluate(own, documents=texts, expected_evidence=evidence or None)


def _quote(item):
    """A gold evidence item as ChunkEvaluator reads it (a quote or a span dict)."""
    if isinstance(item, dict):
        return {"doc_id": item["doc_id"], "start": item["start"], "end": item["end"]}
    return item
