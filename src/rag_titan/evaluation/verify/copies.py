"""
Check 4 for questions whose evidence is in several passages: copies of the evidence sentences.

    found = find_copies(record, index)
    found["conflicts"]               # copies that say something else: the question waits

A comparison, summary or multi-hop question cannot be answered by one other passage, so the
check of verify/alternatives.py does not fit it. But each of its evidence sentences can have
copies elsewhere: a catalog repeating a product sheet, an old version of a policy. Code finds
them, with no model call: a sentence of another passage that names the same subject (the first
name or code of the quote: "Arto Marsh" in "Arto Marsh runs a studio in Corrow", not "Corrow")
and shares most of its words (MIN_SHARED). A copy that only leaves words out
or adds some is an alternative; one that replaces words or numbers ("costs 375 euros" where the
sheet says "costs 347 euros") is a conflict, and the question waits for a person (benchmark
B1: 7 linked questions were accepted on a changed catalog copy). A copy in other words is not
found; one that both adds and leaves out words counts as a conflict (a person looks).
"""

import re

from rag_titan.evaluation.generate.checks import content_words
from rag_titan.evaluation.generate.graph import rare_terms
from rag_titan.evaluation.generate.offer import names_any

# the share of their content words two sentences need in common to be copies; in B1 copies
# share 0.56 or more ("walnut wood" / "frosted glass"), other sentences on the product 0.36 at most
MIN_SHARED = 0.5
SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


def find_copies(record, index):
    """
    Return the check 4 result ({"checked", "alternative_evidence", "related_evidence",
    "conflicts", "unverified"}) from the copies of the record's evidence sentences.

    Args:
        record: a record with expected_evidence spans in several passages.
        index: the PassageIndex of the run.
    """
    found = {"checked": True, "alternative_evidence": [], "related_evidence": [],
             "conflicts": [], "unverified": 0}
    evidence = [span for span in record.get("expected_evidence") or [] if isinstance(span, dict)]
    for span in evidence:
        quote = span.get("quote") or ""
        subject = _subject(quote)
        if subject is None:
            continue                      # no subject to recognise a copy by
        names = [subject]
        for passage in index.passages:
            if not names_any(passage["text"], names):
                continue
            # a passage of the evidence counts too: a sheet can contradict its own catalog copy
            for copy in _copies(quote, names, passage):
                if any(_overlap(copy, own) for own in evidence):
                    continue
                key = "alternative_evidence" if copy.pop("same") else "conflicts"
                if not any(c["doc_id"] == copy["doc_id"] and c["start"] == copy["start"]
                           for c in found[key]):
                    found[key].append(copy)
    return found


def _copies(quote, names, passage):
    """The sentences of a passage that copy the quote, as spans with "same" (and "answer")."""
    words = content_words(quote)
    copies, place = [], 0
    for sentence in SENTENCE_END.split(passage["text"]):
        start = passage["text"].index(sentence, place)
        place = start + len(sentence)
        other = content_words(sentence)
        shared = len(words & other) / len(words | other) if words | other else 0.0
        if shared < MIN_SHARED or not names_any(sentence, names):
            continue
        # leaving words out or adding some says the same; replacing words says something else
        same = not (words - other) or not (other - words)
        span = {"doc_id": passage["doc_id"], "start": passage["start"] + start,
                "end": passage["start"] + place, "quote": sentence, "same": same}
        copies.append(span if span["same"] else {**span, "answer": sentence})
    return copies


def _overlap(span, other):
    """True when two spans share a character of one document."""
    return span["doc_id"] == other.get("doc_id") and span["start"] < other.get("end", -1) \
        and other.get("start", 10 ** 12) < span["end"]


def _subject(quote):
    """The first name or code of the quote (numbers left out), or None."""
    lowered = quote.lower()
    names = [term for term in rare_terms(quote) if not term[0].isdigit() and term in lowered]
    return min(names, key=lowered.index) if names else None
