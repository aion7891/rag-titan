"""
Code checks of suggested answer keys: what a model suggests is kept only when it can be right.

    suggestion = checked_suggestion(record, {"variants": {"24 hours": ["one day", "48 hours"]},
                                             "forbidden_claims": ["48 hours", "24 hours"]})
    # {"fact_variants": {"24 hours": ["one day"]}, "forbidden_claims": ["48 hours"]}

A variant must mean its fact, so it may not bring a number the fact does not have ("48 hours"
is not "24 hours"). A forbidden claim must be what only a wrong answer says, so it may not be
in the right answer or the evidence, nor be a fact or a variant, and it must be specific: two
words or more, or a number ("no" alone would be found in almost any answer). Duplicates and
what the record already has are dropped, and at most MAX_EACH of each are kept.
"""

import re

from rag_titan.evaluation.stages.answer_keys import answer_key_problems

MAX_EACH = 3
MAX_WORDS = 12
NUMBER = re.compile(r"\d+(?:[.,]\d+)*")


def checked_suggestion(record, reply):
    """
    The suggestion that passes the checks, {"fact_variants", "forbidden_claims"}, or {}.

    Args:
        record: the golden question.
        reply: the model's JSON object, with "variants" and "forbidden_claims".
    """
    variants = _variants(record, reply.get("variants"))
    claims = _claims(record, reply.get("forbidden_claims"), variants)
    suggestion = {}
    if variants:
        suggestion["fact_variants"] = variants
    if claims:
        suggestion["forbidden_claims"] = claims
    return suggestion


def _variants(record, suggested):
    """{fact: [variants]} of the record's own facts that pass the checks."""
    if not isinstance(suggested, dict):
        return {}
    facts = {fact.strip().lower(): fact for fact in record.get("required_facts") or []}
    have = record.get("fact_variants") or {}
    kept = {}
    for name, others in suggested.items():
        fact = facts.get(str(name).strip().lower())
        if fact is None or not isinstance(others, list):
            continue                          # a fact the record does not have
        seen = {fact.lower(), *(text.lower() for text in have.get(fact, []))}
        for text in others:
            if _short_text(text) and text.strip().lower() not in seen and \
                    set(NUMBER.findall(text)) <= set(NUMBER.findall(fact)):
                seen.add(text.strip().lower())
                kept.setdefault(fact, []).append(text.strip())
        if fact in kept:
            kept[fact] = kept[fact][:MAX_EACH]
    return kept


def _claims(record, suggested, variants):
    """The suggested forbidden claims that pass the checks."""
    if not isinstance(suggested, list):
        return []
    trial = dict(record, fact_variants=_merged(record.get("fact_variants") or {}, variants))
    seen = {claim.lower() for claim in record.get("forbidden_claims") or []}
    kept = []
    for text in suggested:
        if not _short_text(text) or text.strip().lower() in seen:
            continue
        claim = text.strip()
        specific = len(claim.split()) >= 2 or NUMBER.search(claim)
        if specific and not answer_key_problems(dict(trial, forbidden_claims=[claim])):
            seen.add(claim.lower())
            kept.append(claim)
    return kept[:MAX_EACH]


def _merged(have, new):
    """The variants a record has, with the new ones added."""
    merged = {fact: list(others) for fact, others in have.items()}
    for fact, others in new.items():
        merged.setdefault(fact, []).extend(others)
    return merged


def _short_text(value):
    """True for a non-empty text of at most MAX_WORDS words on one line."""
    return isinstance(value, str) and bool(value.strip()) and "\n" not in value.strip() \
        and len(value.split()) <= MAX_WORDS
