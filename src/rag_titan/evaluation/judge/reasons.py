"""
Why a check failed, in one sentence a person can act on (shown in `golden review`).

    reason_of("faithfulness", code, labels)    # "claims not in the evidence: 2 (Ask the ...)"

Code's own reason when code decided; else what the failing judge's labels say, with their
quotes; when the adjudicator decided, its reason follows (its quote only when it gave none).
"""

from rag_titan.evaluation.judge.claims import split_claims
from rag_titan.evaluation.judge.scores import claim_labels

LIMIT = 160


def reason_of(name, record, code, labels, decision=None):
    """
    Return the reason a check failed.

    Args:
        name: the check.
        record: the golden record.
        code: its code_checks() result.
        labels: the labels of the judge that failed it ({} when none).
        decision: the adjudicator's decision, when it decided the check.
    """
    if code["checks"][name]["outcome"] != "open":
        return _short(code["checks"][name]["reason"])
    found = _from_labels(name, record, code, labels) if labels else ""
    if decision:
        said = decision.get("reason") or decision.get("quote") or "no reason given"
        return _short(f"{found}; the adjudicator: {said}" if found else f"the adjudicator: {said}")
    return _short(found or "a judge found a problem")


def _from_labels(name, record, code, labels):
    """The sentence of a judge's labels for one check, or ""."""
    claims = split_claims(record.get("expected_answer"))
    found = claim_labels(code, labels)
    if name in ("correctness", "faithfulness"):
        wanted = "contradicted" if name == "correctness" else None
        bad = [n for n, label in sorted(found.items())
               if (label == wanted if wanted else label != "supported") and n <= len(claims)]
        if bad:
            what = "contradicted by the evidence" if wanted else "not in the evidence"
            return f"claims {what}: " + "; ".join(f"{n} ({claims[n - 1]})" for n in bad)
        if name == "correctness":
            item = labels.get("answers_question") or {}
            return f"answers the question: {item.get('label')}: {item.get('reason', '')}"
    if name == "completeness":
        facts = [item["fact"] for item in labels.get("missing_key_facts") or []]
        return "key facts no required fact holds: " + "; ".join(facts) if facts else ""
    if name == "evidence_fit":
        item = labels.get("evidence_proves") or {}
        missing = [n for n, fact in (labels.get("facts") or {}).items()
                   if fact["label"] == "missing"]
        extra = f" (required facts not in it: {missing})" if missing else ""
        return f"the evidence proves it: {item.get('label')}: {item.get('reason', '')}{extra}"
    key = {"single_answer": "single_answer", "answerable": "answerable",
           "clear_question": "clear", "fits_brief": "brief"}[name]
    item = labels.get(key) or {}
    return f"{key}: {item.get('label')}: {item.get('quote') or item.get('reason') or ''}"


def _short(text):
    text = " ".join(str(text).split())
    return text if len(text) <= LIMIT else text[:LIMIT - 3] + "..."
