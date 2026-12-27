"""
Check 4 of the cascade: other passages that also answer the question.

    found = find_alternatives(verifier, record, index)
    found["alternative_evidence"]   # spans of other passages that give the same answer
    found["conflicts"]              # spans of passages that give a different answer

Policies are often repeated: the same rule in two handbooks. A RAG that retrieves the second
copy found the answer too, but with only one copy labelled it would be scored as a miss.

The best passages for the question that do not hold its evidence are shown to the verifier in
one call: which answer it (with the exact words), which are only on the topic. Code looks for
every quote in its passage and ignores one it cannot find. Then each answering passage gets the
round trip, with that passage alone as the evidence: the same answer makes it an alternative, a
different one a conflict (the documents contradict each other: a person decides), and "cannot
answer" makes it only related.
"""

from rag_titan.evaluation.adapters.placement import locate
from rag_titan.evaluation.runtime import ModelReplyError, ask_json
from rag_titan.evaluation.verify.answers import round_trip
from rag_titan.evaluation.verify.prompts import ALTERNATIVES, ALTERNATIVES_REMINDER

TOP_K = 10
MIN_QUOTE_WORDS = 3


def find_alternatives(verifier, record, index, top_k=TOP_K):
    """
    Return {"checked", "alternative_evidence", "related_evidence", "conflicts", "unverified"}.

    "checked" is False when the verifier's reply could not be read: the question then keeps its
    own evidence only. "unverified" counts answering passages whose quote was not found.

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
        if span is None:
            found["unverified"] += 1
            continue
        trip = round_trip(verifier, {**record, "expected_evidence": [{"quote":
                                                                      hits[number]["text"]}]})
        if trip["agree"]:
            found["alternative_evidence"].append(span)
        elif trip["declined"]:
            found["related_evidence"].append(_span(hits[number]))
        else:
            found["conflicts"].append({**span, "answer": trip["answer"]})
    return found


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
    listing = "\n\n".join(f"[{n}] {p['text']}" for n, p in enumerate(hits, start=1))
    reply = ask_json(verifier, ALTERNATIVES["text"],
                     f"Question: {question}\n\n{listing}\n\n{ALTERNATIVES_REMINDER}", ["answers"])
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
