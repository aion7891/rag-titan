"""
Check 4 for a multi-hop question, its first hop: does the question's description fit another thing?

    found = find_other_first_hops(verifier, record, index)
    found["other_first_hops"]   # [{"doc_id", "start", "end", "name"}]: other things that fit

A multi-hop question describes its first hop instead of naming it: "Where is the router that
comes with a 30-month warranty assembled?" means the Lumato H4. In benchmark B1 the Glaston V2
router had a 30-month warranty too, so the question had two right answers, and it was accepted:
verify/hops.py checks the second hop only. So:
- code picks the passages that could fit: the best ones for the question (BM25) that hold
  none of its evidence, name no shared term (those are about the same thing: copies and second
  hops) and hold every number of the question ("30" in "30-month");
- the verifier sees them with the first hop (marked MEANT) in one call and names each passage
  that describes another thing fitting every detail (a reply in words is turned into JSON by a
  short second call, as in verify/alternatives.py);
- code keeps a name only when it is in its passage, word for word, and is of the question's
  kind: a kind word of the name ("router" in "Mordane F2 router") must be in the question,
  unless the question asks about any "device" or "product" (in B1, qwen3:4b named a router for
  a question about a lamp).
A passage left means the question waits for review (tag "ambiguous_first_hop"). A reply that
cannot be read leaves "checked" False: the question waits for review too, never accepted.
"""

import re

from rag_titan.evaluation.generate.offer import names_any
from rag_titan.evaluation.runtime import (
    ModelReplyError,
    ask_json,
    check_reply,
    parse_json_reply,
    strip_thinking,
)
from rag_titan.evaluation.verify.alternatives import MAX_JUDGEMENT, _number, _span
from rag_titan.evaluation.verify.prompts import FIRST_HOP, FIRST_HOP_JSON, FIRST_HOP_REMINDER

TOP_K = 10           # passages shown to the verifier at most
SEARCHED = 30        # passages searched before code filters them
NUMBER = re.compile(r"\d+(?:[.,]\d+)?")
ANY_KIND = {"device", "devices", "product", "products", "item", "items", "thing", "things",
            "one", "model", "models"}   # a question with one of these fits a thing of any kind


def find_other_first_hops(verifier, record, index, top_k=TOP_K):
    """
    Return {"checked", "other_first_hops"} for a multi-hop record (nothing to check: no call).

    Args:
        verifier: the checking model (a CachedLLM usually).
        record: a multi-hop record; provenance.shared_terms holds the terms linking its passages.
        index: the PassageIndex of the run.
        top_k: how many passages the verifier judges at most.
    """
    found = {"checked": True, "other_first_hops": []}
    terms = (record.get("provenance") or {}).get("shared_terms") or []
    first = first_hop(record, index)
    hits = candidates(record, index, terms)[:top_k]
    if not terms or not first or not hits:
        return found
    meant = " ".join(span["quote"] for span in first)
    listing = "\n\n".join(f"[{n}] {p['text']}" for n, p in enumerate(hits, start=1))
    message = (f"Question: {record['question']}\n\nMEANT: {meant}\n\n{listing}\n\n"
               f"{FIRST_HOP_REMINDER}")
    try:
        reply = _judgement(verifier, record["question"], message)
    except ModelReplyError:
        return {**found, "checked": False}
    fits = reply["fits"] if isinstance(reply["fits"], list) else []
    seen = set()
    for item in fits:
        item = item if isinstance(item, dict) else {}
        number, name = _number(item.get("passage"), len(hits)), item.get("name")
        if number is None or number in seen or not _named_in(name, hits[number], meant) \
                or not same_kind(name, record["question"]):
            continue
        seen.add(number)
        found["other_first_hops"].append({**_span(hits[number]), "name": name.strip()})
    return found


def _judgement(verifier, question, message):
    """
    The verifier's {"fits": [...]} object; a reply in words goes to a short second call that
    sees that reply, not the passages (prompt first_hop_json).

    Raises:
        ModelReplyError: when neither reply gives the object.
    """
    reply = verifier.ask(FIRST_HOP["text"], message)
    try:
        return check_reply(parse_json_reply(reply, "object"), ["fits"])
    except ValueError:
        words = strip_thinking(reply)[-MAX_JUDGEMENT:]
        return ask_json(verifier, FIRST_HOP_JSON["text"],
                        f"Question: {question}\n\nYour judgement:\n{words}", ["fits"])


def first_hop(record, index):
    """The evidence spans before the passage that answers (the last one): the first hop."""
    evidence = record.get("expected_evidence") or []
    if len(evidence) < 2:
        return []
    last = index.gold({"expected_evidence": evidence[-1:]})
    return [span for span in evidence if not index.gold({"expected_evidence": [span]}) & last]


def candidates(record, index, terms):
    """
    The passages that could fit the question's description, best first: no evidence in them,
    no shared term, and every number of the question.

    Args:
        record: the multi-hop record.
        index: the PassageIndex of the run.
        terms: its shared terms.
    """
    gold = {index.passages[number]["id"] for number in index.gold(record)}
    numbers = NUMBER.findall(record["question"])
    found = []
    for passage, _ in index.search(record["question"], SEARCHED):
        text = passage["text"]
        if passage["id"] in gold or names_any(text, terms):
            continue
        if all(re.search(rf"(?<![\d.,]){re.escape(n)}(?!\d)", text) for n in numbers):
            found.append(passage)
    return found


def _named_in(name, passage, meant):
    """True when the name is in the passage word for word and is not the meant thing's."""
    if not isinstance(name, str) or not name.strip():
        return False
    name = name.strip()
    return names_any(passage["text"], [name]) and not names_any(meant, [name])


def same_kind(name, question):
    """
    True when the named thing can be what the question asks about: each lowercase word of the
    name ("router" in "Mordane F2 router") is a kind; one of them must be in the question
    (singular or plural), unless the question names no kind ("device", "product", ...).

    Args:
        name: the thing's name, as the verifier gave it.
        question: the question.
    """
    kinds = {word for word in re.findall(r"[^\W\d_]+", name) if word.islower()}
    words = set(re.findall(r"[^\W\d_]+", question.lower()))
    plurals = {kind + "s" for kind in kinds}
    return not kinds or bool(words & (kinds | plurals | ANY_KIND))


def first_hop_note(found):
    """The review note of a question whose description fits another thing."""
    other = found["other_first_hops"][0]
    return (f"ambiguous first hop: {other['doc_id']}@{other['start']}-{other['end']} also fits "
            f"the question ({other['name'][:60]!r}): name the thing, or add a detail only it has")
