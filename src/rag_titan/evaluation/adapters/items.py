"""
Retrieved, reranked and context items: from what a RAG returned to chunk ids.

    registry = ChunkRegistry()
    run = run_record("q1", normalize_output(output, "q1"), registry)
    run["retrieved_ids"]          # ["t-3f9a...", "c12"]
    registry.chunk_list()         # every chunk seen, for the evaluator

An item is a dict {"text", "doc_id", "id"} (at least "text" or "id"; "score" and "metadata"
are allowed and ignored) or just its text. A system without stable chunk ids is fine: text
without an id gets an id made from its words, so the same passage gets the same id in every
question and every run, whether it came back from search or as context, with or without a
doc_id, and however its spaces and line breaks were changed.
"""

import hashlib

ITEM_KEYS = ("retrieved", "reranked", "context")
ID_KEYS = {"retrieved": "retrieved_ids", "reranked": "reranked_ids", "context": "context_ids"}
ALLOWED = {"text", "id", "doc_id", "score", "metadata"}
# what a run record copies from the output as it is
COPIED = ("answer", "abstained", "citations", "verified_claims", "task_success", "latency_ms",
          "retrieval_latency_ms", "generation_latency_ms", "cost_usd", "total_tokens")


def check_items(value, key, question_id):
    """
    Return the items of one key as a list of {"text", "id", "doc_id"} dicts (None when absent).

    Args:
        value: a list of items, or for "context" also a single string (the prompt text).
        key: "retrieved", "reranked" or "context".
        question_id: used in error messages.
    """
    where = f"Question {question_id!r}, '{key}'"
    if isinstance(value, str) and key == "context":
        value = [value]
    if not isinstance(value, list):
        raise ValueError(f"{where}: must be a list of items (dicts or texts), "
                         f"got {type(value).__name__}")
    return [_item(item, f"{where} item {number}") for number, item in enumerate(value, start=1)]


def _item(item, where):
    """Check one item and return it as {"text", "id", "doc_id"}."""
    if isinstance(item, str):
        item = {"text": item}
    if not isinstance(item, dict):
        raise ValueError(f"{where}: must be a dict or a text, got {type(item).__name__}")
    unknown = sorted(set(item) - ALLOWED)
    if unknown:
        raise ValueError(f"{where}: unknown keys {unknown}; use {sorted(ALLOWED)}")

    text, chunk_id, doc_id = item.get("text"), item.get("id"), item.get("doc_id")
    if text is not None and (not isinstance(text, str) or not text.strip()):
        raise ValueError(f"{where}: 'text' must be a non-empty text")
    if chunk_id is not None and (isinstance(chunk_id, bool) or
                                 not isinstance(chunk_id, (str, int)) or chunk_id == ""):
        raise ValueError(f"{where}: 'id' must be a text or a whole number")
    if doc_id is not None and not isinstance(doc_id, str):
        raise ValueError(f"{where}: 'doc_id' must be a text")
    if text is None and chunk_id is None:
        raise ValueError(f"{where}: give its 'text' or its 'id'")
    return {"text": text, "id": None if chunk_id is None else str(chunk_id), "doc_id": doc_id}


def item_id(text):
    """A stable id for a passage without one, made from its words (spacing does not matter)."""
    digest = hashlib.sha1(_words(text).encode("utf-8")).hexdigest()
    return f"t-{digest[:12]}"


def _words(text):
    """The text with every run of spaces and line breaks made one space."""
    return " ".join(text.split())


class ChunkRegistry:
    """Collects every item seen in every question, so the evaluator gets one chunk list."""

    def __init__(self):
        self.chunks = {}

    def add(self, items):
        """Register the items and return their chunk ids, in order."""
        return [self._add(item) for item in items]

    def _add(self, item):
        """Register one item; the same id with another text is an error."""
        chunk_id = item["id"] or item_id(item["text"])
        known = self.chunks.setdefault(chunk_id, {"id": chunk_id, "text": None, "doc_id": None})
        if item["text"] is not None:
            if known["text"] is not None and _words(known["text"]) != _words(item["text"]):
                raise ValueError(f"Chunk id {chunk_id!r} came back with two different texts: "
                                 f"{known['text'][:40]!r} and {item['text'][:40]!r}")
            known["text"] = known["text"] or item["text"]       # the first spelling is kept
        if item["doc_id"] is not None:
            known["doc_id"] = known["doc_id"] or item["doc_id"]
        return chunk_id

    def chunk_list(self):
        """Every chunk seen: {"id", "text", "doc_id"} (text or doc_id may be None)."""
        return [dict(chunk) for chunk in self.chunks.values()]


def run_record(question_id, output, registry):
    """
    Turn one checked output into the run record build_dataset() reads.

    Args:
        question_id: the golden question's id.
        output: the dict made by normalize_output().
        registry: the ChunkRegistry of this evaluation.
    """
    run = {"id": question_id}
    for key in ITEM_KEYS:
        if key in output:
            run[ID_KEYS[key]] = registry.add(output[key])
    run.update({key: output[key] for key in COPIED if key in output})
    return run
