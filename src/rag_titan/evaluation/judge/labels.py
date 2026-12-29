"""
Ask a judge for its labels, then check every label by code: a label that breaks a rule is
dropped (and logged), never guessed.

    result = ask_labels(llm, view)
    result["labels"]["claims"]     # {1: {"label": "supported", "quote": "..."}}
    result["dropped"]              # [{"what": "claims 2", "why": "the quote is not in ..."}]

The rules (prompts.REPLY): the label is one of the allowed words; a numbered item exists (items
with no numbers at all, exactly one per claim, are numbered in order); a label that needs proof
has a quote of at least MIN_QUOTE_WORDS words found word for word (case and punctuation aside)
in the evidence passages, or in the passage it names. A reply with no usable JSON after
one retry ends the asking with an "error"; the labels given so far are kept.
"""

from rag_titan.evaluation.judge.claims import normal
from rag_titan.evaluation.judge.prompts import JUDGE, REPLY
from rag_titan.evaluation.judge.view import render_view
from rag_titan.evaluation.runtime import ModelReplyError, ask_json

MIN_QUOTE_WORDS = 2
NUMBERED = ("claims", "facts")


def ask_labels(llm, view):
    """
    Return {"labels", "dropped", "error", "prompt", "calls"} of one judge for one record view.

    The judge fills a template of the keys asked. Labels it gave are kept; the keys it left
    out are asked once more, alone; what is still missing is logged in "dropped".

    Args:
        llm: the judge model (any rag-titan LLM; a CachedLLM keeps runs repeatable).
        view: a judge_view() result.
    """
    result = {"labels": {}, "dropped": [], "error": None, "prompt": JUDGE["version"],
              "calls": 0}
    keys = list(view["keys"])
    for _ in range(2):                  # the keys asked, then the ones the judge left out
        if not keys:
            break
        try:
            reply = ask_json(llm, JUDGE["text"], render_view({**view, "keys": keys}))
        except ModelReplyError as error:
            result["error"] = str(error)
            break
        result["calls"] += 1
        given = [key for key in keys if key in reply]
        labels, dropped = check_labels(reply, {**view, "keys": given})
        result["labels"].update(labels)
        result["dropped"] += dropped
        keys = [key for key in keys if key not in reply]
    result["dropped"] += [{"what": key, "why": "the judge gave no label"} for key in keys]
    return result


def check_labels(reply, view):
    """
    Return (the labels that pass every rule, [{"what", "why"}] of the dropped ones).

    Args:
        reply: the judge's JSON object.
        view: the view the judge was shown.
    """
    labels, dropped = {}, []
    evidence = "\n".join(item["text"] for item in view["passages"] if item["evidence"])
    evidence = evidence or "\n".join(view["quotes"])
    for key in view["keys"]:
        if key == "missing_key_facts":
            labels[key] = _missing_facts(reply.get(key), evidence, dropped)
        elif key in NUMBERED:
            count = len(view["claims"] if key == "claims" else view["facts"])
            labels[key] = _numbered(key, reply.get(key), count, evidence, dropped)
        else:
            found = _single(key, reply.get(key), view, evidence, dropped)
            if found is not None:
                labels[key] = found
    return labels, dropped


def _numbered(key, items, count, evidence, dropped):
    """{n: {"label", "quote"}} of the claims or facts; one label per number, the first wins."""
    allowed, need_quote, _ = REPLY[key]
    if not isinstance(items, list):
        dropped.append({"what": key, "why": "not a list"})
        return {}
    items = [item if isinstance(item, dict) else {} for item in items]
    if len(items) == count and not any("n" in item for item in items):
        items = [{**item, "n": n} for n, item in enumerate(items, start=1)]   # in order, unnumbered
    kept = {}
    for item in items:
        number, label = item.get("n"), _word(item.get("label"))
        what = f"{key} {number}"
        if not isinstance(number, int) or isinstance(number, bool) or not 1 <= number <= count:
            dropped.append({"what": what, "why": f"no {key[:-1]} has this number"})
        elif number in kept:
            dropped.append({"what": what, "why": "labelled twice: the first label is kept"})
        elif label not in allowed:
            dropped.append({"what": what, "why": f"unknown label {item.get('label')!r}"})
        elif label in need_quote and not quoted(item.get("quote"), evidence):
            dropped.append({"what": what, "why": "the quote is not in the evidence passages"})
        else:
            kept[number] = {"label": label, "quote": item.get("quote") or ""}
    return kept


def _missing_facts(items, evidence, dropped):
    """The missing key facts whose quote is in the evidence passages."""
    if not isinstance(items, list):
        dropped.append({"what": "missing_key_facts", "why": "not a list"})
        return []
    kept = []
    for number, item in enumerate(items, start=1):
        item = item if isinstance(item, dict) else {}
        fact = item.get("fact")
        if not isinstance(fact, str) or not fact.strip():
            dropped.append({"what": f"missing_key_facts {number}", "why": "no fact"})
        elif not quoted(item.get("quote"), evidence):
            dropped.append({"what": f"missing_key_facts {number}",
                            "why": "the quote is not in the evidence passages"})
        else:
            kept.append({"fact": fact.strip(), "quote": item["quote"]})
    return kept


def _single(key, item, view, evidence, dropped):
    """One yes/no label, or None when it breaks a rule."""
    allowed, need_quote, names_passage = REPLY[key]
    item = item if isinstance(item, dict) else {}
    label = _word(item.get("label"))
    if label not in allowed:
        dropped.append({"what": key, "why": f"unknown label {item.get('label')!r}"})
        return None
    found = {"label": label, "reason": str(item.get("reason") or "")}
    if label not in need_quote:
        return found
    source = evidence
    if names_passage:
        passage = find_passage(item.get("quote"), item.get("passage"), view["passages"])
        if passage is None:
            dropped.append({"what": key, "why": "the quote is in no passage, or in several "
                                                "and the number names none of them"})
            return None
        source = passage["text"]
        found["passage"] = passage["id"]
    if not quoted(item.get("quote"), source):
        dropped.append({"what": key, "why": "the quote is not in the passage it names"})
        return None
    return {**found, "quote": item["quote"]}


def find_passage(quote, number, passages):
    """
    The passage that holds the quote: the one numbered, else the only one that holds it (a
    judge that copies the right words but writes the wrong number still proved its label).

    Args:
        quote: the judge's quote.
        number: the passage number it gave.
        passages: the view's numbered passages.
    """
    named = next((p for p in passages if p["n"] == number), None)
    if named is not None and quoted(quote, named["text"]):
        return named
    holding = [p for p in passages if quoted(quote, p["text"])]
    return holding[0] if len(holding) == 1 else None


def quoted(quote, source):
    """
    True when the quote is word for word in the source (case and punctuation aside).

    Args:
        quote: the judge's quote.
        source: the text it must come from.
    """
    words = normal(quote) if isinstance(quote, str) else ""
    return len(words.split()) >= MIN_QUOTE_WORDS and f" {words} " in f" {normal(source)} "


def _word(label):
    """A label as one lower case word: "Not in evidence" -> "not_in_evidence"."""
    return "_".join(str(label).lower().split()) if isinstance(label, str) else None
