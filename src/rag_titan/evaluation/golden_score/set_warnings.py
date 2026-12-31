"""
Warnings about a golden set that the score does not show: near duplicates and type balance.

    near_duplicates(records)   # [("g-0004", "g-0019")]: almost the same question twice
    type_balance(records)      # 0.82: 1 when every question type is equally common

Near duplicates are found by words, with no embeddings: two questions whose content words
overlap by at least DUPLICATE_AT (Jaccard) count the same thing twice in every score. Not
counted: a style rewrite of another question ("variant_of", written on purpose), and two
questions with different evidence ("the P4 printer" and "the P2 printer").
"""

import math

from rag_titan.evaluation.generate.checks import content_words
from rag_titan.evaluation.golden_score.parts import question_type

DUPLICATE_AT = 0.8
LOW_BALANCE = 0.5
MAX_SHOWN = 5


def near_duplicates(records):
    """
    Return the pairs of record ids whose questions are almost the same, in file order.

    Args:
        records: the golden questions.
    """
    words = [(record, content_words(record["question"])) for record in records]
    pairs = []
    for number, (first, first_words) in enumerate(words):
        for second, second_words in words[number + 1:]:
            union = first_words | second_words
            if union and len(first_words & second_words) / len(union) >= DUPLICATE_AT \
                    and not _apart(first, second):
                pairs.append((first["id"], second["id"]))
    return pairs


def _apart(first, second):
    """True when two alike questions are meant to differ: a style rewrite, other evidence."""
    root = (first.get("provenance") or {}).get("variant_of") or first["id"]
    other = (second.get("provenance") or {}).get("variant_of") or second["id"]
    if root == other:
        return True
    first_places, second_places = _places(first), _places(second)
    return bool(first_places and second_places and not first_places & second_places)


def _places(record):
    """The record's evidence as comparable items: (doc_id, start) of spans, else the quotes."""
    return {(item.get("doc_id"), item.get("start")) if isinstance(item, dict) else item
            for item in record.get("expected_evidence") or []}


def type_balance(records):
    """
    Return the normalised entropy of the question types: 1 when all are equally common, 0
    when there is one type only, None when no record has a type.

    Args:
        records: the golden questions.
    """
    counts = {}
    for record in records:
        name = question_type(record)
        if name:
            counts[name] = counts.get(name, 0) + 1
    if not counts:
        return None
    if len(counts) == 1:
        return 0.0
    total = sum(counts.values())
    entropy = -sum(count / total * math.log(count / total) for count in counts.values())
    return entropy / math.log(len(counts))


def set_warnings(records):
    """
    Return the warning lines for a golden set ([] when there is nothing to say).

    Args:
        records: the golden questions.
    """
    lines = []
    pairs = near_duplicates(records)
    if pairs:
        shown = ", ".join(f"{first} ~ {second}" for first, second in pairs[:MAX_SHOWN])
        more = f" and {len(pairs) - MAX_SHOWN} more" if len(pairs) > MAX_SHOWN else ""
        lines.append(f"{len(pairs)} near-duplicate question pairs: {shown}{more}")
    balance = type_balance(records)
    if balance is not None and balance < LOW_BALANCE:
        lines.append(f"type balance {balance:.2f}: most questions are of one or two types")
    return lines
