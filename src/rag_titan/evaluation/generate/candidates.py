"""
One candidate question, from its seed to a decision.

    candidate = answerable_candidate(seed, facts, context, rng)
    candidate = linked_candidate(seed, [facts_a, facts_b], context, rng)    # several passages
    candidate["decision"]          # "accept", "review" or "drop"
    candidate["dropped_because"]   # why, when dropped

A candidate never raises for a bad model reply: an unusable reply drops that candidate, with the
reason, and the run goes on. Only the call limit (BudgetExhausted) stops the run.
"""

from rag_titan.evaluation.generate.linked import SKIPPED, offer_facts, write_linked
from rag_titan.evaluation.generate.prompts import OUT_OF_SCOPE
from rag_titan.evaluation.generate.unanswerable import (
    near_miss,
    out_of_scope_question,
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
        reply, problems = write_question(context["generator"], chosen, seed["task_type"],
                                         _guide(context, "write"))
        if problems:
            return _dropped(base, f"code checks: {problems[0]}")
        provenance = {**context["provenance"], "seed_passage": seed["passage"]["id"],
                      "requested_type": seed["task_type"]}
        record = build_record(None, reply, chosen, seed["task_type"], provenance)
        return {**base, **_verified(record, context)}
    except ModelReplyError as error:
        return _dropped(base, f"model reply: {error}")


def linked_candidate(seed, facts_per_passage, context, rng):
    """
    Write and verify one question that needs several passages; return the candidate.

    Args:
        seed: {"passage", "passages", "task_type", "terms"} from the plan.
        facts_per_passage: the checked facts of each of the seed's passages, in seed order.
        context: the run context (see answerable_candidate()).
        rng: the random generator of this seed.
    """
    base = {"passage": seed["passage"]["id"], "requested_type": seed["task_type"],
            "passages": [passage["id"] for passage in seed["passages"]]}
    offered = offer_facts(facts_per_passage, seed["terms"], context["used"], rng,
                          seed["task_type"])
    if not offered:
        return _dropped(base, "no unused fact in one of the linked passages")
    try:
        reply, chosen, problems = write_linked(context["generator"], offered, seed,
                                               _guide(context, "write"))
        if problems == [SKIPPED]:
            return _dropped(base, f"skipped: {SKIPPED}")
        if problems:
            return _dropped(base, f"code checks: {problems[0]}")
        provenance = {**context["provenance"], "seed_passage": seed["passage"]["id"],
                      "seed_passages": base["passages"], "shared_terms": list(seed["terms"]),
                      "requested_type": seed["task_type"]}
        record = build_record(None, reply, chosen, seed["task_type"], provenance)
        return {**base, **_verified(record, context)}
    except ModelReplyError as error:
        return _dropped(base, f"model reply: {error}")


def _verified(record, context):
    """The verification cascade's part of a candidate."""
    result = verify_question(record, context["verifier"], context["index"],
                             context["same_model"], context["keep_parametric"],
                             context["accept_at"], context["review_at"])
    return {key: result[key] for key in ("record", "decision", "confidence", "dropped_because",
                                         "round_trip", "closed_book", "tags", "note",
                                         "alternatives")}


def unanswerable_candidate(source, context):
    """Make and check one near miss of an accepted question; return the candidate."""
    base = {"passage": None, "requested_type": "unanswerable", "variant_of": source["id"]}
    try:
        question, problems = near_miss(context["generator"], source,
                                       _guide(context, "near_miss"))
        if problems:
            return _dropped(base, f"code checks: {problems[0]}")
        check = verify_unanswerable(context["verifier"], question, context["index"])
    except ModelReplyError as error:
        return _dropped(base, f"model reply: {error}")
    record = unanswerable_record(None, question, source, context["provenance"])
    return {**base, **_unanswerable(record, check, context)}


def out_of_scope_candidate(topic, context):
    """Ask and check one question on a topic of the brief's Out of scope; return the candidate."""
    base = {"passage": None, "requested_type": "unanswerable", "out_of_scope": topic}
    try:
        question, problems = out_of_scope_question(context["generator"], topic,
                                                   _guide(context, "out_of_scope"))
        if problems:
            return _dropped(base, f"code checks: {problems[0]}")
        check = verify_unanswerable(context["verifier"], question, context["index"])
    except ModelReplyError as error:
        return _dropped(base, f"model reply: {error}")
    provenance = {**context["provenance"], "prompts": {**context["provenance"]["prompts"],
                                                       "out_of_scope": OUT_OF_SCOPE["version"]}}
    record = unanswerable_record(None, question, None, provenance, topic)
    return {**base, **_unanswerable(record, check, context)}


def _unanswerable(record, check, context):
    """The decision part of a checked unanswerable candidate."""
    decision, value, why = unanswerable_decision(check, context["same_model"],
                                                 context["accept_at"], context["review_at"])
    record["validation"] = {"method": "auto", "confidence": round(value, 3),
                            "checks": UNANSWERABLE_CHECKS}
    return {"record": record, "decision": decision, "confidence": value,
            "dropped_because": why, "closed_book": check["closed_book"],
            "answered_by": check["answered_by"]}


def _guide(context, role):
    """The brief's guidance for one prompt ("" without a brief)."""
    return context.get("guidance", {}).get(role, "")


def _dropped(base, why):
    """A candidate that stopped before verification."""
    return {**base, "record": None, "decision": "drop", "confidence": 0.0,
            "dropped_because": why}
