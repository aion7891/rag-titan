"""
The panel: code, then two blind judges, then an adjudicator for what they disagree on.

    verdict = judge_record(record, documents, index, {"judge": a, "reviewer": b})
    verdict["status"]        # "pass", "fix" or "unsure"
    verdict["decided_by"]    # {check: "code" | "judges" | "adjudicator" | "unsure"}

    record ─► code checks ─► judge A ─┐ (the same message: B never sees A)
                         └► judge B ─┴► code compares the OUTCOME of each open check
                                          agree    ─► their score
                                          disagree ─► adjudicator ─► pass / fail / unsure

"Is the question clear?" is asked apart, with the question only (clarity.py), and so is its
dispute: the adjudicator then reads the question and both judges' labels, no passages.

Status: "unsure" when any check is unsure (a person decides), else "fix" when any score is
below 1, else "pass". The score (the mean of the checks) only sorts; the status decides trust.
"""

from rag_titan.evaluation.judge.adjudicate import adjudicate
from rag_titan.evaluation.judge.clarity import add_clarity, settle_clarity
from rag_titan.evaluation.judge.labels import ask_labels
from rag_titan.evaluation.judge.prompts import VERSIONS
from rag_titan.evaluation.judge.reasons import reason_of
from rag_titan.evaluation.judge.rules import CHECKS, code_checks
from rag_titan.evaluation.judge.scores import check_scores, outcome_of, record_score
from rag_titan.evaluation.judge.view import judge_view


def judge_record(record, documents, index, models, brief=None):
    """
    Judge one golden record; return its verdict.

    Args:
        record: one golden record.
        documents: {doc_id: text} of the documents.
        index: a PassageIndex of their passages.
        models: {"judge": llm, "reviewer": llm, "adjudicator": llm (default: the judge)}.
        brief: the loaded brief, or None.
    """
    judge, reviewer = models.get("judge"), models.get("reviewer")
    if judge is None or reviewer is None:
        raise ValueError("judge_record needs a judge and a reviewer: one judge alone is not "
                         "a review")
    code = code_checks(record, documents, brief)
    view = judge_view(record, code, index, brief)
    a = add_clarity(judge, view, ask_labels(judge, view))
    b = add_clarity(reviewer, view, ask_labels(reviewer, view))
    one, two = check_scores(record, code, a["labels"]), check_scores(record, code, b["labels"])
    scores, decided, disputed = {}, {}, []
    for name in CHECKS:
        if code["checks"][name]["outcome"] != "open":
            scores[name], decided[name] = one[name], "code"
        elif outcome_of(one[name]) is not None and outcome_of(one[name]) == outcome_of(two[name]):
            scores[name], decided[name] = round((one[name] + two[name]) / 2, 3), "judges"
        else:
            disputed.append(name)
    adjudicator = models.get("adjudicator") or judge
    referee = adjudicate(adjudicator, record, view,
                         [name for name in disputed if name != "clear_question"],
                         a["labels"], b["labels"])
    if "clear_question" in disputed:
        referee = settle_clarity(adjudicator, view, a["labels"], b["labels"], referee)
    for name in disputed:
        scores[name], decided[name] = _decided(referee["decisions"][name], one[name], two[name])
    return {"id": record.get("id"), "status": _status(scores, decided),
            "score": record_score(scores), "scores": scores, "decided_by": decided,
            "reasons": _reasons(record, code, scores, decided,
                                ((a["labels"], one), (b["labels"], two)), referee),
            "labels": {"code": code["checks"], "a": a, "b": b, "adjudicator": referee},
            "calls": {"judge": a["calls"], "reviewer": b["calls"],
                      "adjudicator": referee["calls"]},
            "prompts": dict(VERSIONS)}


def _decided(decision, one, two):
    """(score, decided_by) of a disputed check from the adjudicator's decision."""
    if decision["outcome"] == "pass":
        return 1.0, "adjudicator"
    if decision["outcome"] == "fail":     # in a dispute at most one judge scored below 1
        low = next((score for score in (one, two) if isinstance(score, float) and score < 1),
                   0.0)
        return low, "adjudicator"
    return None, "unsure"


def _status(scores, decided):
    """"unsure", "fix" or "pass"."""
    if "unsure" in decided.values():
        return "unsure"
    if any(isinstance(score, float) and score < 1 for score in scores.values()):
        return "fix"
    return "pass"


def _reasons(record, code, scores, decided, judges, referee):
    """[{"check", "reason"}] of every check that failed or is unsure."""
    found = []
    for name in CHECKS:
        score = scores[name]
        if decided[name] == "unsure":
            found.append({"check": name, "reason": "unsure: "
                          + referee["decisions"][name]["reason"]})
        elif isinstance(score, float) and score < 1:
            labels = next((labels for labels, own in judges
                           if outcome_of(own[name]) == "fail"), {})
            decision = referee["decisions"].get(name) if decided[name] == "adjudicator" else None
            found.append({"check": name,
                          "reason": reason_of(name, record, code, labels, decision)})
    return found
