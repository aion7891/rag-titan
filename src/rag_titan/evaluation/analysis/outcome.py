"""
Did the pipeline answer a question correctly? Decided without a judge model.

    outcome, basis = answer_outcome(query, scores)

Order of evidence, first one that exists:
    "task_success"      a label you or a judge gave: used as it is
    forbidden claims    an answer that writes one of its "forbidden_claims" is wrong
    "abstained"         for a question the documents cannot answer: refusing is right
    required facts      every "required_facts" item must be in the answer
    answer F1           the answer must overlap the expected answer by at least 0.5

Forbidden claims and the last two are word matching, so a correct answer in other words can be
marked wrong. The basis is returned so a report can say which rule decided.
"""

# an answer F1 below this counts as wrong (the same line failed_queries() draws)
LOW_ANSWER_F1 = 0.5


def answer_outcome(query, scores):
    """
    Return (outcome, basis): outcome is True, False or None (cannot be told).

    Args:
        query: the query dict (with "answer", "answerable", "abstained", ...).
        scores: the generation scores of this query (a per_query row), or {}.
    """
    if query.get("task_success") is not None:
        return bool(query["task_success"]), "task_success"
    if scores.get("forbidden_claims_found"):
        return False, "forbidden_claims"

    if query.get("answerable") is False:
        if query.get("abstained") is None:
            return None, None
        return bool(query["abstained"]), "abstained"

    if "answer" not in query:
        return None, None
    coverage = scores.get("required_fact_coverage")
    if coverage is not None:
        return coverage >= 1.0, "required_facts"
    answer_f1 = scores.get("answer_f1")
    if answer_f1 is not None:
        return answer_f1 >= LOW_ANSWER_F1, "answer_f1"
    return None, None
