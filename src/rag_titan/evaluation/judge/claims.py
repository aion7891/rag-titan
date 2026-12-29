"""
Split an expected answer into claims, by code: the judges label each claim, never the split.

    split_claims("Laptops are returned within 14 days, and a lost one is reported within a day.")
    # ["Laptops are returned within 14 days", "a lost one is reported within a day"]
    copied("Laptops are returned within 14 days", evidence)     # True: word for word

A claim ends at a sentence end, a ";", a list line, or ", and" / ", but" / ", while" /
", whereas" (a plain "and" is kept: "salt and pepper" is one claim). A piece of fewer than
MIN_WORDS words joins its neighbour. The same answer always gives the same claims, so the
faithfulness score (supported claims / claims) is the same on every run.
"""

import re

MIN_WORDS = 3
SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
CLAUSE = re.compile(r";\s*|,\s+(?:and|but|while|whereas)\s+", re.I)
BULLET = re.compile(r"^\s*(?:[-*+•]|\d+[.)])\s+")
ABBREVIATIONS = ("e.g.", "i.e.", "etc.", "dr.", "mr.", "mrs.", "ms.", "no.", "vs.", "approx.",
                 "fig.", "art.", "sec.", "p.")
PUNCTUATION = re.compile(r"[^\w%€$£]+")


def split_claims(answer):
    """
    Return the claims of an answer, in order ([] for an empty answer).

    Args:
        answer: the expected answer of a golden record.
    """
    if answer is None:
        return []
    if not isinstance(answer, str):
        raise ValueError(f"expected_answer must be a text, got {type(answer).__name__}")
    pieces = []
    for line in answer.splitlines():
        line = BULLET.sub("", line).strip()
        for sentence in _sentences(line):
            pieces += [piece for piece in CLAUSE.split(sentence)]
    return _joined([piece.strip().rstrip(".;,:").strip() for piece in pieces])


def copied(claim, evidence):
    """
    True when the claim is word for word in the evidence (case and punctuation aside).

    Args:
        claim: one claim.
        evidence: the text of the evidence quotes.
    """
    words = normal(claim)
    return bool(words) and f" {words} " in f" {normal(evidence)} "


def normal(text):
    """Lower case words and numbers, single spaces: for comparing texts."""
    return " ".join(PUNCTUATION.sub(" ", (text or "").lower()).split())


def _sentences(line):
    """The sentences of a line; "e.g. hotels" or "Dr. Lee" does not end one."""
    parts = SENTENCE_END.split(line)
    sentences = []
    for part in parts:
        if sentences and sentences[-1].lower().endswith(ABBREVIATIONS):
            sentences[-1] += " " + part
        else:
            sentences.append(part)
    return sentences


def _joined(pieces):
    """Join a piece of fewer than MIN_WORDS words to the claim before it (or after it)."""
    claims, waiting = [], ""
    for piece in pieces:
        if not piece:
            continue
        piece = f"{waiting} {piece}".strip() if waiting else piece
        waiting = ""
        if len(piece.split()) >= MIN_WORDS:
            claims.append(piece)
        elif claims:
            claims[-1] += " " + piece
        else:
            waiting = piece
    if waiting:
        claims.append(waiting)
    return claims
