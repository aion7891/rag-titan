"""
Step B: write a question and its answer from chosen facts, then check them by code.

    facts = pick_facts(facts, "numeric", rng)
    reply, problems = write_question(llm, facts, "numeric")
    record = build_record("g-0001", reply, facts, "numeric", provenance)

The model sees only the facts, never the passage again: that keeps the answer inside the checked
quotes. A question that fails a code check is written again once, with the problems listed; if
it fails again it is dropped, and the problems say why.
"""

import json

from rag_titan.evaluation.generate.checks import answer_facts, question_problems
from rag_titan.evaluation.generate.prompts import TYPE_GUIDE, WRITE
from rag_titan.evaluation.runtime import ask_json

REPLY_KEYS = ["question", "expected_answer", "required_facts"]


def pick_facts(facts, task_type, rng, used=()):
    """
    Return the fact to write a question of this type from (a list of one), or [] when none fits.

    A fact of the wanted kind is preferred; a procedural question takes the longest such quote.
    Any fact will do for "fact"; the type is confirmed from the record later. Facts in `used`
    (spans (doc_id, start, end) that already made a question) are not offered again.
    """
    if task_type not in TYPE_GUIDE:
        raise ValueError(f"Unknown question type {task_type!r}; use {sorted(TYPE_GUIDE)}")
    if used:
        facts = [fact for fact in facts
                 if (fact["doc_id"], fact["start"], fact["end"]) not in used]
    fitting = [fact for fact in facts if fact["kind"] == task_type]
    if task_type == "fact":
        fitting = fitting or list(facts)
    if not fitting:
        return []
    if task_type == "procedural":
        return [max(fitting, key=lambda fact: len(fact["quote"]))]
    return [rng.choice(fitting)]


def write_question(llm, facts, task_type, guidance=""):
    """
    Return (the writer's reply, problems): problems is [] when the question passed every check.

    Args:
        llm: the writing model.
        facts: the chosen facts (pick_facts()).
        task_type: the type of question to write.
        guidance: the brief's block for the writer, added after the rules ("" without one).

    Raises:
        ModelReplyError: when the model gave no usable JSON object.
    """
    task = {"type": task_type, "guidance": TYPE_GUIDE[task_type],
            "facts": [{"statement": fact["statement"], "quote": fact["quote"]} for fact in facts]}
    user = json.dumps(task, ensure_ascii=False, indent=1)
    quotes = [fact["quote"] for fact in facts]
    instructions = WRITE["text"] + guidance
    reply = ask_json(llm, instructions, user, REPLY_KEYS)
    problems = question_problems(reply, quotes)
    if problems:
        again = (f"{user}\n\nYour last question failed these checks: {'; '.join(problems)}. "
                 "Write it again.")
        reply = ask_json(llm, instructions, again, REPLY_KEYS)
        problems = question_problems(reply, quotes)
    return reply, problems


def build_record(record_id, reply, facts, task_type, provenance):
    """Return the golden record of a written question (not yet verified: validated is False)."""
    return {
        "id": record_id,
        "question": reply["question"].strip(),
        "expected_answer": reply["expected_answer"].strip(),
        "required_facts": answer_facts([fact.strip() for fact in reply["required_facts"]],
                                       reply["question"]),
        "expected_evidence": [{"doc_id": fact["doc_id"], "start": fact["start"],
                               "end": fact["end"], "quote": fact["quote"]} for fact in facts],
        "answerable": True,
        "task_type": task_type,
        "validated": False,
        "provenance": dict(provenance),
    }
