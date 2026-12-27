"""
One candidate question, from its seed to a decision.

    candidate = answerable_candidate(seed, facts, context, rng)
    candidate["decision"]          # "accept", "review" or "drop"
    candidate["dropped_because"]   # why, when dropped

A candidate never raises for a bad model reply: an unusable reply drops that candidate, with the
reason, and the run goes on. Only the call limit (BudgetExhausted) stops the run.
"""

from rag_titan.evaluation.generate.unanswerable import (
    near_miss,
    unanswerable_decision,
    unanswerable_record,
    verify_unanswerable,
)
from rag_titan.evaluation.generate.writer import build_record, pick_facts, write_question
from rag_titan.evaluation.runtime import ModelReplyError
from rag_titan.evaluation.verify.cascade import verify_question

UNANSWERABLE_CHECKS = ["code_checks", "search", "closed_book"]


def answerable_candidate(seed, facts, context, rng):
    """
    Write and verify one question from a seed; return the candidate.

    Args:
        seed: {"passage", "task_type"} from the plan.
        facts: the checked facts of the seed's passage (Step A).
        context: {"generator", "verifier", "index", "same_model", "keep_parametric",
            "accept_at", "review_at", "provenance", "used"} (see run_context.py).
        rng: the random generator of this seed.
    """
    base = {"passage": seed["passage"]["id"], "requested_type": seed["task_type"]}
    chosen = pick_facts(facts, seed["task_type"], rng, context["used"])
    if not chosen:
        return _dropped(base, "no unused fact of this kind in the passage")
    try:
        reply, problems = write_question(context["generator"], chosen, seed["task_type"])
        if problems:
            return _dropped(base, f"code checks: {problems[0]}")
        provenance = {**context["provenance"], "seed_passage": seed["passage"]["id"],
                      "requested_type": seed["task_type"]}
        record = build_record(None, reply, chosen, seed["task_type"], provenance)
        result = verify_question(record, context["verifier"], context["index"],
                                 context["same_model"], context["keep_parametric"],
                                 context["accept_at"], context["review_at"])
    except ModelReplyError as error:
        return _dropped(base, f"model reply: {error}")
    return {**base, **{key: result[key] for key in ("record", "decision", "confidence",
                                                     "dropped_because", "round_trip",
                                                     "closed_book", "tags", "note",
                                                     "alternatives")}}


def unanswerable_candidate(source, context):
    """Make and check one near miss of an accepted question; return the candidate."""
    base = {"passage": None, "requested_type": "unanswerable", "variant_of": source["id"]}
    try:
        question, problems = near_miss(context["generator"], source)
        if problems:
            return _dropped(base, f"code checks: {problems[0]}")
        check = verify_unanswerable(context["verifier"], question, context["index"])
    except ModelReplyError as error:
        return _dropped(base, f"model reply: {error}")
    decision, value, why = unanswerable_decision(check, context["same_model"],
                                                 context["accept_at"], context["review_at"])
    record = unanswerable_record(None, question, source, context["provenance"])
    record["validation"] = {"method": "auto", "confidence": round(value, 3),
                            "checks": UNANSWERABLE_CHECKS}
    return {**base, "record": record, "decision": decision, "confidence": value,
            "dropped_because": why, "closed_book": check["closed_book"],
            "answered_by": check["answered_by"]}


def _dropped(base, why):
    """A candidate that stopped before verification."""
    return {**base, "record": None, "decision": "drop", "confidence": 0.0,
            "dropped_because": why}
