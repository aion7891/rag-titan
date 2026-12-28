"""
Score check 4 on the B1 catalogs: were the copies of a fact found, and the changed ones flagged?

    numbers = score_alternatives([(record, "accept"), (record, "review"), ...], truth)

Every fact copied into a catalog page has a group: the sheet's sentence and its copies. For a
record whose evidence is one member, the other members with the same value should be in its
alternative_evidence, and the ones with another value in its conflicting_evidence (and the
record must not be accepted).
"""


def score_alternatives(decided, truth):
    """
    Return {"alternative_recall", "alternative_precision", "conflict_recall",
    "conflict_precision", "conflicts_accepted", "records"}: pairs are (found, total).

    Args:
        decided: (record, decision) pairs of the accepted and review records.
        truth: the truth of build_corpus(..., catalogs=N).
    """
    groups = {}
    for fact in truth["facts"]:
        groups.setdefault((fact["entity"], fact["attribute"]), []).append(fact)
    counts = {"alt_found": 0, "alt_total": 0, "alt_right": 0, "alt_given": 0, "con_found": 0,
              "con_total": 0, "con_right": 0, "con_given": 0, "accepted": 0, "records": 0}
    for record, decision in decided:
        if record.get("answerable") is False:
            continue
        own = [fact for span in record.get("expected_evidence") or []
               for fact in truth["facts"] if _overlaps(span, fact)]
        others = [member for fact in own for member in groups[(fact["entity"],
                                                               fact["attribute"])]
                  if not any(member is mine for mine in own)]
        same = [m for m in others if any(m["values"] == mine["values"] for mine in own)]
        differ = [m for m in others if not any(m is s for s in same)]
        _count(counts, record, decision, same, differ)
    return {"alternative_recall": (counts["alt_found"], counts["alt_total"]),
            "alternative_precision": (counts["alt_right"], counts["alt_given"]),
            "conflict_recall": (counts["con_found"], counts["con_total"]),
            "conflict_precision": (counts["con_right"], counts["con_given"]),
            "conflicts_accepted": counts["accepted"], "records": counts["records"]}


def _count(counts, record, decision, same, differ):
    """Add one record's expected and found alternatives and conflicts to the counts."""
    alternatives = record.get("alternative_evidence") or []
    conflicts = record.get("conflicting_evidence") or []
    counts["records"] += bool(same or differ)
    counts["alt_total"] += len(same)
    counts["alt_found"] += sum(any(_overlaps(s, m) for s in alternatives) for m in same)
    counts["alt_given"] += len(alternatives)
    counts["alt_right"] += sum(any(_overlaps(s, m) for m in same) for s in alternatives)
    counts["con_total"] += len(differ)
    counts["con_found"] += sum(any(_overlaps(s, m) for s in conflicts) for m in differ)
    counts["con_given"] += len(conflicts)
    counts["con_right"] += sum(any(_overlaps(s, m) for m in differ) for s in conflicts)
    counts["accepted"] += bool(differ) and decision == "accept"


def _overlaps(span, fact):
    """True when a record's span and a fact's sentence share a character of one document."""
    return isinstance(span, dict) and span.get("doc_id") == fact["doc_id"] \
        and span["start"] < fact["end"] and fact["start"] < span["end"]
