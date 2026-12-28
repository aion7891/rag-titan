"""
The verification cascade of a written question, cheapest check first.

    result = verify_question(record, verifier, index, same_model=False)
    result["decision"]    # "accept", "review" or "drop"

1. structure and quotes: done by code when the question was written (generate/checks.py)
2. round trip: the verifier answers from the evidence only; it must agree, or the question drops
3. closed book: if the verifier answers right without documents, it drops (or is tagged
   "parametric" and kept, with keep_parametric=True)
4. alternatives: other passages that answer it too become alternative_evidence; one that answers
   differently is a conflict, and the question waits for review (verify/alternatives.py); so
   does a question whose check 4 could not be read. A question whose evidence is in several
   passages skips it (tag "alternatives_skipped"): no single other passage can stand in for it
5. type: the type is confirmed from the record, then tested (verify/by_type.py): a numeric
   answer's numbers are in the quotes, every passage of a comparison or summary gives a
   required fact, no passage alone answers a multi-hop question (else it becomes a one-passage
   question). It runs before check 4, so a reclassified question still gets check 4
Then the confidence is the product of the factors (verify/confidence.py), the difficulty is
measured, and the record gets "hops" (its evidence passages) and, for multi-hop, "evidence_order"
(its spans in the order they must be found: the first hop first).
"""

from rag_titan.evaluation.generate.classify import confirm_type
from rag_titan.evaluation.generate.difficulty import difficulty
from rag_titan.evaluation.verify.alternatives import find_alternatives
from rag_titan.evaluation.verify.answers import closed_book, round_trip
from rag_titan.evaluation.verify.by_type import check_by_type
from rag_titan.evaluation.verify.confidence import (
    ACCEPT_AT,
    REVIEW_AT,
    SAME_MODEL,
    alternatives_factor,
    confidence,
    decide,
    round_trip_factor,
)

CHECKS = ["quote", "code_checks", "round_trip", "closed_book", "alternatives", "type"]
TYPE_FAILED = 0.6
# check 4 for a question whose evidence is in several passages: skipped, nothing found
SKIPPED = {"checked": True, "skipped": True, "alternative_evidence": [], "related_evidence": [],
           "conflicts": [], "unverified": 0}


def verify_question(record, verifier, index, same_model, keep_parametric=False,
                    accept_at=ACCEPT_AT, review_at=REVIEW_AT):
    """
    Return {"record", "decision", "confidence", "factors", "dropped_because", "round_trip",
    "closed_book", "tags", "note", "alternatives"}: the record gets its confirmed type,
    difficulty, other evidence and validation block.

    Args:
        record: a written record (writer.build_record()).
        verifier: the model that checks it (a CachedLLM usually).
        index: a PassageIndex of the passages, for check 4 and the difficulty.
        same_model: True when the generator and the verifier are the same model.
        keep_parametric: keep questions the verifier answers without documents.
        accept_at: the confidence from which a question is accepted.
        review_at: the confidence from which it waits for review instead of being dropped.
    """
    trip = round_trip(verifier, record)
    if not trip["agree"]:
        why = "the evidence does not answer it" if trip["declined"] else (
            f"the verifier's answer differs (facts {trip['coverage']:.0%}, F1 {trip['f1']:.2f})")
        return _result(record, "drop", 0.0, {}, f"round trip: {why}", trip, None)
    book, tags = closed_book(verifier, record), []
    if book["correct"] and not keep_parametric:
        return _result(record, "drop", 0.0, {}, "closed book: answered without the documents",
                       trip, book)
    if book["correct"]:
        tags.append("parametric")
    typed = check_by_type(verifier, {**record, "task_type": confirm_type(record)}, index)
    record = typed["record"]
    if not typed["passed"]:
        tags.append("reclassified" if typed["reclassified"] else "type_check")
    several = len(index.gold(record)) > 1
    found = SKIPPED if several else find_alternatives(verifier, record, index)
    tags += _check4_tags(found)
    factors = {"round_trip": round_trip_factor(trip["f1"]), "closed_book": 1.0,
               "alternatives": alternatives_factor(found),
               "type": 1.0 if typed["passed"] else TYPE_FAILED}
    if same_model:
        factors["models"] = SAME_MODEL
    value = confidence(factors)
    checked = {**record, **_other_evidence(found), **_hops(record, index),
               **_without_signals(difficulty(record, index))}
    decision = "review" if found["conflicts"] else decide(value, accept_at, review_at)
    if decision == "accept" and not found["checked"]:
        decision = "review"  # check 4 could not run: other passages may answer it differently
    return _result(checked, decision, value, factors, None, trip, book, tags, found,
                   typed["note"])


def _check4_tags(found):
    """The tags check 4 leaves on a question."""
    if found.get("skipped"):
        return ["alternatives_skipped"]
    return (["conflict"] if found["conflicts"] else []) + \
        ([] if found["checked"] else ["alternatives_unchecked"])


def _hops(record, index):
    """"hops": the passages the evidence is in; "evidence_order" for a multi-hop question."""
    hops = {"hops": max(len(index.gold(record)), 1)}
    if record.get("task_type") == "multi_hop":
        hops["evidence_order"] = list(range(len(record["expected_evidence"])))
    return hops


def _other_evidence(found):
    """The keys check 4 adds to a record: only the ones with something in them."""
    keys = {"alternative_evidence": found["alternative_evidence"],
            "related_evidence": found["related_evidence"],
            "conflicting_evidence": found["conflicts"]}
    return {key: value for key, value in keys.items() if value}


def _without_signals(measured):
    """The difficulty fields a golden record keeps."""
    return {"difficulty": measured["difficulty"], "difficulty_score": measured["difficulty_score"]}


def _result(record, decision, value, factors, why, trip, book, tags=(), found=None,
            type_note=None):
    """The outcome of the cascade; the record carries its validation block."""
    checks = CHECKS[:3] if why is not None else [
        check for check in CHECKS if check != "alternatives"
        or (found["checked"] and not found.get("skipped"))]
    record = {**record, "validation": {"method": "auto", "confidence": round(value, 3),
                                       "checks": checks}}
    note = None
    if found and found["conflicts"]:
        first = found["conflicts"][0]
        note = (f"conflict: {first['doc_id']}@{first['start']}-{first['end']} answers "
                f"differently ({first['answer'][:80]!r}): check which document is right")
    elif type_note:
        note = type_note
    elif found and not found["checked"] and decision == "review":
        note = ("other passages not checked (the verifier's reply could not be read): check "
                "that no other document answers it differently")
    summary = None if found is None else {
        "checked": found["checked"], "skipped": bool(found.get("skipped")),
        "alternatives": len(found["alternative_evidence"]),
        "related": len(found["related_evidence"]), "conflicts": len(found["conflicts"]),
        "unverified": found["unverified"]}
    return {"record": record, "decision": decision, "confidence": value, "factors": factors,
            "dropped_because": why, "round_trip": trip["answer"],
            "closed_book": book["answer"] if book else None, "tags": list(tags), "note": note,
            "alternatives": summary}
