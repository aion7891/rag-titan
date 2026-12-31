"""
Suggested answer keys in a review: the person accepts all of them, some, or none.

    lines = key_lines(record)                       # for the screen
    accepted = choose_keys(record, input, print)    # None: quit; "later": skip
    record = accept_keys(record, accepted, by="Asha")

Accepted suggestions join "fact_variants" and "forbidden_claims", and the record keeps who
decided and when in validation["answer_keys"]. These keys are not part of what the golden judge
checks (trust.JUDGED_KEYS), so accepting them keeps its verdicts up to date. prune_keys() drops
what an edit made wrong: variants of a fact that is gone, a claim now in the answer.
"""

from rag_titan.evaluation.generate.review_files import signed
from rag_titan.evaluation.stages.answer_keys import answer_key_problems

CHOICES = "(a) accept all  (p) pick  (n) none  (s) later  (q) quit"


def has_suggestions(record):
    """True when the record has suggested answer keys waiting for a person."""
    suggested = record.get("suggested")
    return isinstance(suggested, dict) and bool(_items(suggested))


def key_lines(record):
    """The lines of the screen that show a record's answer keys and suggestions."""
    lines = []
    for fact, others in (record.get("fact_variants") or {}).items():
        lines.append(f"  Also as:  {fact} = {'; '.join(others)}")
    if record.get("forbidden_claims"):
        lines.append(f"  Never:    {'; '.join(record['forbidden_claims'])}")
    if has_suggestions(record):
        lines.append("  Suggested answer keys (a model wrote them; accept only what is right):")
        lines += [f"    {_shown(kind, fact, text)}" for kind, fact, text in
                  _items(record["suggested"])]
    return lines


def choose_keys(record, ask, show):
    """
    Ask which suggestions to accept; return {"fact_variants", "forbidden_claims"} (possibly
    empty: none), "later" to decide another time, or None to quit (q, Ctrl-D or Ctrl-C).

    Args:
        record: a record with suggestions.
        ask: a function like input().
        show: a function like print().
    """
    items = _items(record["suggested"])
    try:
        while True:
            choice = ask(f"  Suggested keys: {CHOICES}: ").strip().lower()
            if choice in ("a", "n"):
                return _grouped(items if choice == "a" else [])
            if choice == "p":
                return _grouped([item for item in items if ask(
                    f"    {_shown(*item)}? (y/n): ").strip().lower() == "y"])
            if choice in ("s", "q"):
                return "later" if choice == "s" else None
            show(f"  Type one letter: {CHOICES}")
    except (EOFError, KeyboardInterrupt):
        return None


def accept_keys(record, accepted, by=None):
    """
    The record with the accepted keys added, the suggestions gone and the decision kept.

    Args:
        record: the golden question.
        accepted: {"fact_variants": {fact: [texts]}, "forbidden_claims": [texts]}.
        by: the reviewer's name, or None.
    """
    offered = len(_items(record.get("suggested") or {}))
    taken = len(_items(accepted))
    changed = {key: value for key, value in record.items() if key != "suggested"}
    variants = {fact: list(others) for fact, others in
                (changed.get("fact_variants") or {}).items()}
    for fact, others in (accepted.get("fact_variants") or {}).items():
        variants[fact] = variants.get(fact, []) + [text for text in others
                                                    if text not in variants.get(fact, [])]
    claims = list(changed.get("forbidden_claims") or [])
    claims += [text for text in accepted.get("forbidden_claims") or [] if text not in claims]
    changed.update({"fact_variants": variants, "forbidden_claims": claims})
    changed = prune_keys(changed)
    validation = dict(changed.get("validation") or {})
    validation["answer_keys"] = signed({"accepted": taken, "declined": offered - taken}, by)
    return {**changed, "validation": validation}


def prune_keys(record):
    """
    The record without the answer keys that no longer fit it: variants of a fact it does not
    require any more, and forbidden claims that its answer or evidence now holds. An empty key
    is removed.

    Args:
        record: the golden question (after an edit, or with new keys).
    """
    changed = dict(record)
    facts = record.get("required_facts") or []
    variants = {fact: others for fact, others in (record.get("fact_variants") or {}).items()
                if fact in facts and others}
    claims = [claim for claim in record.get("forbidden_claims") or []
              if not answer_key_problems(dict(record, fact_variants=variants,
                                              forbidden_claims=[claim]))]
    for key, value in (("fact_variants", variants), ("forbidden_claims", claims)):
        changed.pop(key, None)
        if value:
            changed[key] = value
    return changed


def _items(keys):
    """[(kind, fact, text)] of answer keys: ("variant", fact, text) or ("claim", None, text)."""
    items = []
    variants = keys.get("fact_variants") if isinstance(keys.get("fact_variants"), dict) else {}
    for fact, others in variants.items():
        items += [("variant", fact, text) for text in others or [] if isinstance(text, str)]
    claims = keys.get("forbidden_claims") if isinstance(keys.get("forbidden_claims"), list) \
        else []
    items += [("claim", None, text) for text in claims if isinstance(text, str)]
    return items


def _grouped(items):
    """The (kind, fact, text) items back as {"fact_variants", "forbidden_claims"}."""
    variants, claims = {}, []
    for kind, fact, text in items:
        if kind == "variant":
            variants.setdefault(fact, []).append(text)
        else:
            claims.append(text)
    return {"fact_variants": variants, "forbidden_claims": claims}


def _shown(kind, fact, text):
    """One suggestion as the person reads it."""
    if kind == "variant":
        return f"{fact!r} may also be written {text!r}"
    return f"a right answer never says {text!r}"
