"""
Is the question clear? Each judge is asked apart, and sees the question only.

    a = add_clarity(judge, view, ask_labels(judge, view))      # a["labels"]["clear"]
    referee = settle_clarity(adjudicator, view, a["labels"], b["labels"], referee)

The judges used to answer "clear" in their big reply, beside the passages, and small models
mixed "clear" with "answered by the documents": in B3 run 4, 4 of the 5 false alarms on clean
records said "the name is only given in the documents". Without the passages they cannot.
In a dispute the adjudicator reads the question and both judges' labels and reasons, still no
passages (the same message as judge A would only repeat A's cached reply). Its "yes" passes,
"no" fails, and "unsure" or a reply that cannot be read leaves the check unsure: never a pass.
"""

import json

from rag_titan.evaluation.judge.labels import check_labels
from rag_titan.evaluation.judge.prompts import CLARITY, CLARITY_DISPUTE
from rag_titan.evaluation.runtime import ModelReplyError, ask_json

TEMPLATE = '{"label": "", "reason": ""}'


def clarity_message(question):
    """
    The user message of one judge: the question, then the JSON to fill.

    Args:
        question: the golden question.
    """
    return (f"QUESTION: {question}\n\nFill in this JSON object and reply with it only.\n"
            f"{TEMPLATE}\nLabels: yes or no")


def add_clarity(llm, view, result):
    """
    Ask one judge whether the question is clear, when code left clear_question open.

    Args:
        llm: the judge.
        view: the record's judge_view().
        result: that judge's ask_labels() result.

    Returns:
        The result with labels["clear"] (when the reply was usable), the call and what was
        dropped added.
    """
    if "clear_question" not in view["open"]:
        return result
    labels, dropped, calls = dict(result["labels"]), list(result["dropped"]), result["calls"]
    try:
        reply = ask_json(llm, CLARITY["text"], clarity_message(view["question"]))
        calls += 1
        found, lost = check_labels({"clear": reply.get("clear", reply)},
                                   {**view, "keys": ["clear"]})
        labels.update(found)
        dropped += lost
    except ModelReplyError as error:
        dropped.append({"what": "clear", "why": str(error)})
    return {**result, "labels": labels, "dropped": dropped, "calls": calls}


def settle_clarity(llm, view, labels_a, labels_b, referee):
    """
    Decide a clear_question dispute; return the adjudicate() result with its decision.

    Args:
        llm: the adjudicator.
        view: the record's judge_view().
        labels_a: judge A's labels.
        labels_b: judge B's labels.
        referee: the adjudicate() result of the other disputed checks.
    """
    said = "\n".join(f"CHECKER {name} SAID: {_said(labels)}"
                     for name, labels in (("A", labels_a), ("B", labels_b)))
    message = (f"QUESTION: {view['question']}\n\n{said}\n\n{CLARITY_DISPUTE}\n\nFill in this "
               f"JSON object and reply with it only.\n{TEMPLATE}\nLabels: yes or no or unsure")
    decision = {"outcome": "unsure", "quote": "", "passage": None,
                "reason": "no usable decision"}
    calls, error_text = referee["calls"], referee["error"]
    try:
        reply = ask_json(llm, CLARITY["text"], message)
        calls += 1
        label = str(reply.get("label", "")).strip().lower()
        reason = str(reply.get("reason") or "")
        outcome = {"yes": "pass", "no": "fail", "unsure": "unsure"}.get(label)
        if outcome:
            decision = {**decision, "outcome": outcome, "reason": reason}
        else:
            decision["reason"] = f"unknown label {reply.get('label')!r}"
    except ModelReplyError as error:
        decision["reason"] = f"no usable decision: {error}"
        error_text = error_text or str(error)
    decisions = {**referee["decisions"], "clear_question": decision}
    return {**referee, "decisions": decisions, "calls": calls, "error": error_text}


def _said(labels):
    """One judge's clarity label as the adjudicator reads it."""
    clear = labels.get("clear")
    if not clear:
        return "no usable label"
    return json.dumps({"label": clear["label"], "reason": clear.get("reason", "")})
