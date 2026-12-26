"""
The verification cascade of a written question, cheapest check first.

    result = verify_question(record, verifier, index, same_model=False)
    result["decision"]    # "accept", "review" or "drop"

1. structure and quotes: done by code when the question was written (generate/checks.py)
2. round trip: the verifier answers from the evidence only; it must agree, or the question drops
3. closed book: if the verifier answers right without documents, it drops (or is tagged
   "parametric" and kept, with keep_parametric=True)
5. type: the type is confirmed from the record; a numeric answer's numbers must be in the quotes
Then the confidence is the product of the factors (verify/confidence.py), and the difficulty is
measured. Check 4 (other passages that also answer) comes in 0.16.3.
"""

from rag_titan.evaluation.generate.classify import confirm_type, numbers_in_evidence
from rag_titan.evaluation.generate.difficulty import difficulty
from rag_titan.evaluation.verify.answers import closed_book, round_trip
from rag_titan.evaluation.verify.confidence import (
    ACCEPT_AT,
    REVIEW_AT,
    SAME_MODEL,
    confidence,
    decide,
    round_trip_factor,
)

CHECKS = ["quote", "code_checks", "round_trip", "closed_book", "type"]


def verify_question(record, verifier, index, same_model, keep_parametric=False,
                    accept_at=ACCEPT_AT, review_at=REVIEW_AT):
    """
    Return {"record", "decision", "confidence", "factors", "dropped_because", "round_trip",
    "closed_book", "tags"}: the record gets its confirmed type, difficulty and validation block.

    Args:
        record: a written record (writer.build_record()).
        verifier: the model that checks it (a CachedLLM usually).
        index: a PassageIndex of the passages, for the difficulty.
        same_model: True when the generator and the verifier are the same model.
        keep_parametric: keep questions the verifier answers without documents.
        accept_at, review_at: the confidence lines of the decision.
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
    confirmed = confirm_type(record)
    factors = {"round_trip": round_trip_factor(trip["f1"]), "closed_book": 1.0,
               "type": 1.0 if confirmed != "numeric" or numbers_in_evidence(record) else 0.6}
    if same_model:
        factors["models"] = SAME_MODEL
    value = confidence(factors)
    checked = {**record, "task_type": confirmed, **_without_signals(difficulty(
        {**record, "task_type": confirmed}, index))}
    return _result(checked, decide(value, accept_at, review_at), value, factors, None, trip,
                   book, tags)


def _without_signals(measured):
    """The difficulty fields a golden record keeps."""
    return {"difficulty": measured["difficulty"], "difficulty_score": measured["difficulty_score"]}


def _result(record, decision, value, factors, why, trip, book, tags=()):
    """The outcome of the cascade; the record carries its validation block."""
    record = {**record, "validation": {"method": "auto", "confidence": round(value, 3),
                                       "checks": CHECKS if why is None else CHECKS[:3]}}
    return {"record": record, "decision": decision, "confidence": value, "factors": factors,
            "dropped_because": why, "round_trip": trip["answer"],
            "closed_book": book["answer"] if book else None, "tags": list(tags)}
