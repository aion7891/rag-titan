"""
R, the risks part of the golden set score: does a question cover each risk the brief names?

    part = risks(records, brief)
    part     # {"score": 0.5, "detail": "1 of 2 risks have a question",
             #  "missing": ["late refunds for printers"]}

The brief's Risks section is split into items at bullets ("- "), ";", ",", "." and " and ".
Words that only say "wrong" (wrong, incorrect, mistake, ...) are left out. An item is covered
when one question holds more than half of its other words, in its question, expected answer,
required facts or evidence. "number", "amount" and "figure" also match a required fact with a
digit in it. It is word matching: a question that covers a risk in
other words is not counted, so read the uncovered items before writing new questions.
"""

import re

from rag_titan.evaluation.generate.checks import content_words

# words that say a mistake happens, not what it is about
GENERIC = {"wrong", "incorrect", "mistake", "mistaken", "missing", "bad", "error", "false",
           "invented", "made", "up", "give", "giving", "answer", "assistant", "not", "no",
           "any", "about", "risk", "outdated", "old"}
NUMBER_WORDS = {"number", "amount", "figure"}
SPLIT = re.compile(r"[;,.]|\band\b|(?:^|\s)[-*+]\s")      # the brief keeps Risks on one line


def risk_items(brief):
    """
    The brief's Risks as a list of items, or [] when the brief does not change them.

    Args:
        brief: a loaded brief (load_brief()) or None.
    """
    text = ((brief or {}).get("changed") or {}).get("risks")
    if not text:
        return []
    items = [item.strip() for item in SPLIT.split(str(text))]
    return [item for item in items if content_words(item) - GENERIC]


def risks(records, brief):
    """
    R: the share of the brief's Risks items that at least one question covers.

    Args:
        records: the golden questions.
        brief: a loaded brief or None (then the part is n/a).
    """
    items = risk_items(brief)
    if not items:
        return {"score": None, "detail": "no Risks in the brief", "missing": []}
    texts = [_record_words(record) for record in records]
    missing = [item for item in items if not any(_covers(words, item) for words in texts)]
    covered = len(items) - len(missing)
    return {"score": covered / len(items), "detail": f"{covered} of {len(items)} risks have a "
            "question", "missing": missing}


def covering_ids(records, item):
    """
    The ids of the questions that cover one risk item.

    Args:
        records: the golden questions.
        item: one risk item, from risk_items().
    """
    return [record["id"] for record in records if _covers(_record_words(record), item)]


def _covers(words, item):
    """True when the record's words hold more than half of the item's meaningful words."""
    wanted = content_words(item) - GENERIC
    found = {word for word in wanted if word in words}
    return len(found) > len(wanted) / 2


def _record_words(record):
    """The content words of a record's question, answer, facts and evidence quotes."""
    facts = [str(fact) for fact in record.get("required_facts") or []]
    quotes = [item.get("quote", "") if isinstance(item, dict) else str(item)
              for item in record.get("expected_evidence") or []]
    text = " ".join([record.get("question") or "", record.get("expected_answer") or ""]
                    + facts + quotes)
    words = content_words(text)
    if any(re.search(r"\d", fact) for fact in facts):
        words |= NUMBER_WORDS
    return words
