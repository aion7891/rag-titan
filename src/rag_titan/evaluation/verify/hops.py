"""
Check 4 for a multi-hop question: the other passages its first hop could lead to.

    found = find_other_hops(verifier, record, index)
    found["other_answers"]          # passages that make it a question with several answers

A multi-hop question goes from its first passage, through a shared term, to the passage that
answers it. Every other passage that holds the term could be that second hop too: "What else
is assembled in the factory town of the Mordane R7 kettle?" has as many right answers as there
are sheets naming that town (benchmark B1: 3 sheets, one answer in the golden set). So each
such passage gets the round trip together with the first hop:
- the same answer: an alternative second hop (a catalog's copy of the answering sheet);
- another answer: the question has several right answers, and waits for review;
- "cannot answer": only related (another product by the same designer says nothing about
  where the designer's studio is).
The result has the keys of find_alternatives() (verify/alternatives.py) and "other_answers".
Not covered: a first-hop fact that another document contradicts.
"""

from rag_titan.evaluation.generate.offer import names_any
from rag_titan.evaluation.verify.alternatives import _span
from rag_titan.evaluation.verify.answers import round_trip

MAX_OTHER_HOPS = 5  # round trips at most per question: the passages naming the term, in order


def find_other_hops(verifier, record, index, most=MAX_OTHER_HOPS):
    """
    Return the check 4 result of a multi-hop record, or None when it has no shared terms.

    Args:
        verifier: the checking model (a CachedLLM usually).
        record: a multi-hop record; its first evidence span is the first hop, and
            provenance.shared_terms holds the terms that link its passages.
        index: the PassageIndex of the run.
        most: how many other passages naming a shared term get the round trip.
    """
    terms = (record.get("provenance") or {}).get("shared_terms") or []
    evidence = record.get("expected_evidence") or []
    if not terms or len(evidence) < 2:
        return None
    found = {"checked": True, "alternative_evidence": [], "related_evidence": [],
             "conflicts": [], "unverified": 0, "other_answers": []}
    gold = index.gold(record)
    last = index.gold({"expected_evidence": evidence[-1:]})
    first = [span for span in evidence if not index.gold({"expected_evidence": [span]}) & last]
    others = [passage for number, passage in enumerate(index.passages)
              if number not in gold and names_any(passage["text"], terms)]
    for passage in others[:most]:
        pair = {**record, "expected_evidence": first + [{"quote": passage["text"]}]}
        trip = round_trip(verifier, pair)
        whole = {**_span(passage), "quote": passage["text"]}
        if trip["agree"]:
            found["alternative_evidence"].append(whole)
        elif trip["declined"]:
            found["related_evidence"].append(_span(passage))
        else:
            found["other_answers"].append({**whole, "answer": trip["answer"]})
    return found
