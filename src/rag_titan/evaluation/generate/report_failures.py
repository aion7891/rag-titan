"""
The failed questions of a report, and the draft records `golden from-report` writes for them.

    failed_in_report(report)    # [{"id": "g-0007", "code": "RETRIEVAL_MISS"}, ...]

A report of `rag-titan evaluate --golden` has an analysis with one failure code per failed
question; an older report without it still lists failed queries (reports/failures.py), then
without a code.
"""

from rag_titan.evaluation.reports.failures import failed_queries

# what a draft must not inherit from the question it was made from: a person's checks, the
# release mark, and the run marks of other commands
NOT_INHERITED = ("validation", "critical", "suggested", "distractor_check", "decision", "note")


def failed_in_report(report):
    """
    Return [{"id", "code"}] of the failed questions, each once, in report order.

    Args:
        report: a report dict of `rag-titan evaluate`; "code" is None when the report has no
            analysis (made without --golden).
    """
    if not isinstance(report, dict):
        raise ValueError("The report must be a JSON object, the output of rag-titan evaluate")
    analysis = report.get("analysis")
    if isinstance(analysis, dict) and isinstance(analysis.get("failures"), list):
        found = [(item.get("id"), item.get("code")) for item in analysis["failures"]
                 if isinstance(item, dict)]
    else:
        found = [(item["query_id"], None) for item in failed_queries(report)]
    failures, seen = [], set()
    for question_id, code in found:
        if isinstance(question_id, str) and question_id not in seen:
            seen.add(question_id)
            failures.append({"id": question_id, "code": code})
    return failures


def draft_record(candidate, original, kind, taken):
    """
    The draft record of a kept candidate: a free id, unvalidated, with "from_failure".

    Args:
        candidate: a rewrite or near-miss candidate with its record and "from_failure".
        original: the failed golden question it was made from.
        kind: "rewrite" or "near-miss", the end of the new id.
        taken: the ids already used.
    """
    record = dict(candidate["record"])
    if kind == "rewrite":                 # a copy of the original: drop what was its own
        record = {key: value for key, value in record.items() if key not in NOT_INHERITED}
        record["expected_evidence"] = original["expected_evidence"]    # as the person wrote it
        if "task_type" not in original:
            record.pop("task_type", None)
    record.update(id=free_id(f"{original['id']}-{kind}", taken), validated=False,
                  from_failure=dict(candidate["from_failure"]))
    if candidate["decision"] == "review":
        record["note"] = candidate.get("dropped_because") or \
            "the check was not sure: confirm the documents do not answer it"
    return record


def free_id(base, taken):
    """base, or base-2, base-3, ... when it is taken."""
    if base not in taken:
        return base
    number = 2
    while f"{base}-{number}" in taken:
        number += 1
    return f"{base}-{number}"
