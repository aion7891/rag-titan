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


def extra_evidence_items(record):
    """Return (key, span) for every other-evidence span of the record."""
    return [(key, item) for key in EXTRA_EVIDENCE for item in record.get(key) or []]


def _is_span(item):
    """True for a dict with a text doc_id and whole-number start and end."""
    if not isinstance(item, dict) or not isinstance(item.get("doc_id"), str):
        return False
    return all(isinstance(item.get(key), int) and not isinstance(item.get(key), bool)
               for key in ("start", "end"))
