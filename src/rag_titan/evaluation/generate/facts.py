"""
Step A: facts with quotes, each quote checked by code.

    facts, dropped = extract_facts(llm, passage)
    facts[0]   # {"statement", "quote", "kind", "doc_id", "start", "end"}

The model lists facts and the exact words that state them. Code then looks for every quote in
the passage (spacing may differ, the words may not) and drops the ones it cannot find. This one
check removes most made-up evidence before any question exists. A kept quote takes its words
from the document, so its offsets are exact.
"""

from rag_titan.evaluation.adapters.placement import locate
from rag_titan.evaluation.generate.prompts import FACTS
from rag_titan.evaluation.runtime import ask_json

KINDS = ("fact", "numeric", "procedural", "conditional")
MIN_QUOTE_WORDS = 3


def extract_facts(llm, passage):
    """
    Return (facts, dropped): the facts whose quote is in the passage, and how many were not.

    Args:
        llm: the generator model (a CachedLLM usually).
        passage: a passage from split_passages().

    Raises:
        ModelReplyError: when the model gave no usable list of facts.
    """
    raw = ask_json(llm, FACTS["text"], passage["text"], ["statement", "quote"], shape="list")
    facts, dropped = [], 0
    for item in raw:
        fact = _checked(item, passage)
        if fact is None:
            dropped += 1
        elif not any(fact["start"] == kept["start"] and fact["end"] == kept["end"]
                     for kept in facts):
            facts.append(fact)
    return facts, dropped


def _checked(item, passage):
    """Return the fact with exact offsets, or None when its quote is not in the passage."""
    quote, statement = item.get("quote"), item.get("statement")
    if not isinstance(quote, str) or not isinstance(statement, str) or not statement.strip():
        return None
    if len(quote.split()) < MIN_QUOTE_WORDS:
        return None
    span = locate(quote.strip(), passage["text"])
    if span is None:
        return None
    start, end = span
    kind = item.get("kind") if item.get("kind") in KINDS else "fact"
    return {"statement": statement.strip(), "quote": passage["text"][start:end], "kind": kind,
            "doc_id": passage["doc_id"], "start": passage["start"] + start,
            "end": passage["start"] + end}
