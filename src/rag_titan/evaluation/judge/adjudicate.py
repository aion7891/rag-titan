"""
The adjudicator: decides only the checks the two judges disagreed on, with proof.

    result = adjudicate(llm, record, view, ["correctness"], labels_a, labels_b)
    result["decisions"]["correctness"]     # {"outcome": "fail", "quote": "...", ...}

It reads the same record and passages as the judges, the disputed checks, and both judges'
labels for them (the judges never saw each other's). For each check it says pass, fail or
unsure. Code checks every decision. A pass must quote the passage that proves it (word for
word); a fail of correctness, faithfulness, completeness or evidence_fit needs a reason (what is
missing has nothing to quote); single_answer and answerable quote the passage that answers;
clear_question and fits_brief give a reason. A decision that breaks a rule, or is missing,
becomes "unsure": a person decides it in `golden review`.
"""

import json

from rag_titan.evaluation.judge.labels import find_passage
from rag_titan.evaluation.judge.prompts import ADJUDICATE, MEANING
from rag_titan.evaluation.judge.view import KEYS, render_record
from rag_titan.evaluation.runtime import ModelReplyError, ask_json

OUTCOMES = ("pass", "fail", "unsure")
REASON_ONLY = ("clear_question", "fits_brief")
PASS_NEEDS_QUOTE = ("correctness", "faithfulness", "completeness", "evidence_fit")


def adjudicate(llm, record, view, disputed, labels_a, labels_b):
    """
    Return {"decisions": {check: {"outcome", "quote", "passage", "reason"}}, "dropped",
    "error", "prompt", "calls"}; every disputed check has a decision.

    Args:
        llm: the adjudicator model.
        record: the golden record.
        view: its judge_view().
        disputed: the checks the judges disagreed on.
        labels_a: judge A's checked labels.
        labels_b: judge B's checked labels.
    """
    result = {"decisions": {}, "dropped": [], "error": None, "prompt": ADJUDICATE["version"],
              "calls": 0}
    if disputed:
        try:
            reply = ask_json(llm, ADJUDICATE["text"],
                             adjudication_message(view, disputed, labels_a, labels_b),
                             ["decisions"])
            result["calls"] = 1
            result["decisions"] = check_decisions(reply, record, view, disputed,
                                                  result["dropped"])
        except ModelReplyError as error:
            result["error"] = str(error)
    for name in disputed:
        result["decisions"].setdefault(name, _unsure("no usable decision"))
    return result


def adjudication_message(view, disputed, labels_a, labels_b):
    """
    The adjudicator's user message: the record, the disputes, both label sets, the template.

    Args:
        view: the record's judge_view().
        disputed: the disputed checks.
        labels_a: judge A's labels.
        labels_b: judge B's labels.
    """
    checks = "\n".join(f"- {name}: {MEANING[name]}" for name in disputed)
    keys = [key for name in disputed for key in KEYS[name]]
    shape = {"decisions": [{"check": name, "outcome": "", "quote": "", "passage": 0,
                            "reason": ""} for name in disputed]}
    return (render_record(view) + f"\n\nDISPUTED CHECKS:\n{checks}"
            + f"\n\nCHECKER A SAID:\n{_shown(labels_a, keys)}"
            + f"\n\nCHECKER B SAID:\n{_shown(labels_b, keys)}"
            + "\n\nFill in this JSON object and reply with it only. Every quote is copied "
            "exactly from a passage.\n" + json.dumps(shape)
            + "\nOutcomes: pass or fail or unsure")


def check_decisions(reply, record, view, disputed, dropped):
    """
    Return {check: decision} of the decisions that pass every rule; log the others.

    Args:
        reply: the adjudicator's JSON object.
        record: the golden record.
        view: its judge_view().
        disputed: the disputed checks.
        dropped: a list the refused decisions are added to.
    """
    items = reply.get("decisions") if isinstance(reply.get("decisions"), list) else []
    found = {}
    for item in items:
        item = item if isinstance(item, dict) else {}
        name, outcome = item.get("check"), str(item.get("outcome") or "").strip().lower()
        if name not in disputed or name in found:
            continue
        if outcome not in OUTCOMES:
            why = f"unknown outcome {item.get('outcome')!r}"
        else:
            why = _proof_problem(name, outcome, item, record, view)
        if why:
            dropped.append({"what": f"adjudicator {name}", "why": why})
            found[name] = _unsure(why)
            continue
        passage = find_passage(item.get("quote"), item.get("passage"), view["passages"])
        found[name] = {"outcome": outcome, "quote": item.get("quote") or "",
                       "passage": passage and passage["id"],
                       "reason": str(item.get("reason") or "")}
    return found


def _proof_problem(name, outcome, item, record, view):
    """Why a decision lacks the proof it needs, or None."""
    if outcome == "unsure" or name in REASON_ONLY:
        return None
    if name in PASS_NEEDS_QUOTE and outcome == "fail":
        # what is missing has no words to quote; a wrong fail costs a person one look
        return None if (item.get("reason") or item.get("quote")) else "a fail needs a reason"
    answerable = record.get("answerable", True) is not False
    if name == "answerable" and (outcome == "pass") != answerable:
        return None                    # "the documents do not answer it" has nothing to quote
    if find_passage(item.get("quote"), item.get("passage"), view["passages"]) is None:
        return "the quote is in no passage, or in several and the number names none of them"
    return None


def _shown(labels, keys):
    """One judge's labels for some keys, as JSON ("no label" when it gave none)."""
    shown = {key: labels[key] for key in keys if key in labels}
    return json.dumps(shown, ensure_ascii=False) if shown else "no label"


def _unsure(why):
    return {"outcome": "unsure", "quote": "", "passage": None, "reason": why}
