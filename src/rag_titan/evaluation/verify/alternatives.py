"""
Check 4 of the cascade: other passages that also answer the question.

    found = find_alternatives(verifier, record, index)
    found["alternative_evidence"]   # spans of other passages that give the same answer
    found["conflicts"]              # spans of passages that give a different answer

Policies are often repeated: the same rule in two handbooks. A RAG that retrieves the second
copy found the answer too, but with only one copy labelled it would be scored as a miss.

The best passages for the question that do not hold its evidence are shown to the verifier in
one call: which answer it (with the exact words), which are only on the topic (a reply in
words is turned into JSON by a short second call). Code looks for every quote in its passage:
one it cannot find never makes an alternative. Then each answering passage gets the round
trip, with that passage alone as the evidence: the same answer makes it an alternative, a
different one a conflict (the documents contradict each other: a person decides), and "cannot
answer" makes it only related. When no reply can be read, the question waits for review
(cascade.py).
"""

from rag_titan.evaluation.adapters.placement import locate
from rag_titan.evaluation.runtime import (
    ModelReplyError,
    ask_json,
    check_reply,
    parse_json_reply,
    strip_thinking,
)
from rag_titan.evaluation.verify.answers import round_trip
from rag_titan.evaluation.verify.prompts import (
    ALTERNATIVES,
    ALTERNATIVES_JSON,
    ALTERNATIVES_REMINDER,
)

TOP_K = 10
MIN_QUOTE_WORDS = 3
MAX_JUDGEMENT = 4000  # characters of a reply in words passed to the JSON call


def find_alternatives(verifier, record, index, top_k=TOP_K):
    """
    Return {"checked", "alternative_evidence", "related_evidence", "conflicts", "unverified"}.

    "checked" is False when the verifier's reply could not be read: the question then keeps its
    own evidence only. "unverified" counts answering passages whose quote was not found: they
    can be conflicts or related, never alternatives.

    Args:
        verifier: the checking model (a CachedLLM usually).
        record: an answerable record with expected_evidence spans.
        index: the PassageIndex of the run.
        top_k: how many passages without the evidence are judged.
    """
    found = {"checked": True, "alternative_evidence": [], "related_evidence": [],
             "conflicts": [], "unverified": 0}
    hits = _candidates(record, index, top_k)
    if not hits:
        return found
    try:
        answers, related = _judge(verifier, record["question"], hits)
    except ModelReplyError:
        return {**found, "checked": False}
    found["related_evidence"] = [_span(hits[number]) for number in related]
    for number, span in answers:
        _sort_answer(found, verifier, record, hits[number], span)
    return found


def _sort_answer(found, verifier, record, passage, span):
    """
    Put one answering passage in found, from the round trip on that passage alone.

    A passage whose quote was not found (span None) is still checked: a different answer is a
    conflict, with the whole passage as its span (in B1, 3 conflicts were accepted because
    their quote was not word for word). It never becomes alternative evidence.
    """
    trip = round_trip(verifier, {**record, "expected_evidence": [{"quote": passage["text"]}]})
    if span is None:
        found["unverified"] += 1
    if trip["agree"]:
        if span is not None:
            found["alternative_evidence"].append(span)
    elif trip["declined"]:
        found["related_evidence"].append(_span(passage))
    else:
        whole = {**_span(passage), "quote": passage["text"]}
        found["conflicts"].append({**(span or whole), "answer": trip["answer"]})


def _candidates(record, index, top_k):
    """The best passages for the question that do not hold its evidence."""
    gold = {index.passages[number]["id"] for number in index.gold(record)}
    hits = [passage for passage, _ in index.search(record["question"], top_k + len(gold))
            if passage["id"] not in gold]
    return hits[:top_k]


def _judge(verifier, question, hits):
    """
    Return ([(hit number, quote span or None)], [hit numbers of related passages]).

    Raises:
        ModelReplyError: when the verifier gives no usable {"answers": [...]} object.
    """
    reply = _judgement(verifier, question, hits)
    answers, related = reply["answers"], reply.get("related") or []
    if not isinstance(answers, list) or not isinstance(related, list):
        raise ModelReplyError('"answers" and "related" must be lists', str(reply))
    picked = {}
    for item in answers:
        entry = item if isinstance(item, dict) else {"passage": item}
        number = _number(entry.get("passage"), len(hits))
        if number is not None and number not in picked:
            picked[number] = _located(entry.get("quote"), hits[number])
    numbers = {_number(value, len(hits)) for value in related} - {None} - set(picked)
    return list(picked.items()), sorted(numbers)


def _judgement(verifier, question, hits):
    """
    The verifier's {"answers", "related"} object. A reply in words is turned into JSON by a
    short second call that sees that reply, not the passages (prompt alternatives_json).

    Raises:
        ModelReplyError: when neither reply gives the object.
    """
    listing = "\n\n".join(f"[{n}] {p['text']}" for n, p in enumerate(hits, start=1))
    reply = verifier.ask(ALTERNATIVES["text"],
                         f"Question: {question}\n\n{listing}\n\n{ALTERNATIVES_REMINDER}")
    try:
        return check_reply(parse_json_reply(reply, "object"), ["answers"])
    except ValueError:
        words = strip_thinking(reply)[-MAX_JUDGEMENT:]
        return ask_json(verifier, ALTERNATIVES_JSON["text"],
                        f"Question: {question}\n\nYour judgement:\n{words}", ["answers"])


def _number(value, count):
    """The 0-based hit number of a passage number the verifier gave, or None."""
    if isinstance(value, str) and value.strip().isdigit():
        value = int(value)
    if not isinstance(value, int) or isinstance(value, bool) or not 1 <= value <= count:
        return None
    return value - 1


def _located(quote, passage):
    """The quote as an exact span of the document, or None when it is not in the passage."""
    if not isinstance(quote, str) or len(quote.split()) < MIN_QUOTE_WORDS:
        return None
    place = locate(quote.strip(), passage["text"])
    if place is None:
        return None
    start, end = place
    return {**_span(passage, start, end), "quote": passage["text"][start:end]}


def _span(passage, start=0, end=None):
    """A span of the document, from offsets inside the passage (the whole passage by default)."""
    end = len(passage["text"]) if end is None else end
    return {"doc_id": passage["doc_id"], "start": passage["start"] + start,
            "end": passage["start"] + end}
