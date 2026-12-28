"""
Step B for questions that need several passages: comparison, multi-hop and summary.

    offered = offer_facts([facts_of_a, facts_of_b], ["arto kell"], used, rng)
    # {"A1": fact, "A2": fact, "B1": fact}
    reply, chosen, problems = write_linked(llm, offered, seed)

Code picks the facts the writer may use, up to 3 of each passage, the ones that name a shared
term first. The writer says which ones its answer uses ("facts": ["A1", "B1"]); those become the
evidence, in passage order (for multi-hop: the first hop, then the second). Code then checks
that every passage gives a fact (a summary: 3 at least), that a multi-hop question does not
write the shared term (it would let one passage answer it alone), that every passage of a
comparison or summary holds a required fact (check 5 tests it again), and the usual question
checks. A summary may have one required fact per passage.
"""

import json
import re

from rag_titan.evaluation.generate.checks import question_problems
from rag_titan.evaluation.generate.prompts import LINKED, LINKED_GUIDE
from rag_titan.evaluation.generate.relational import MIN_GROUP
from rag_titan.evaluation.runtime import ask_json
from rag_titan.evaluation.stages.answer_metrics import fact_found
from rag_titan.evaluation.verify.by_type import CONTRIBUTING

REPLY_KEYS = ["question", "expected_answer", "required_facts", "facts"]
MAX_OFFERED = 3
LETTERS = "ABCDE"


def offer_facts(facts_per_passage, terms, used, rng):
    """
    Return {label: fact}, or {} when a passage has no unused fact.

    Args:
        facts_per_passage: the checked facts of each passage of the seed, in seed order.
        terms: the shared terms of the seed.
        used: evidence spans (doc_id, start, end) that already made a question.
        rng: the random generator of this seed.
    """
    offered = {}
    for letter, facts in zip(LETTERS, facts_per_passage):
        free = [fact for fact in facts if (fact["doc_id"], fact["start"], fact["end"]) not in used]
        if not free:
            return {}
        rng.shuffle(free)
        free.sort(key=lambda fact: not names_any(fact["quote"], terms))
        for number, fact in enumerate(free[:MAX_OFFERED], start=1):
            offered[f"{letter}{number}"] = fact
    return offered


def names_any(text, terms):
    """True when the text holds one of the terms as whole words (any case)."""
    return any(re.search(rf"(?<!\w){re.escape(term)}(?!\w)", text, re.I) for term in terms)


def write_linked(llm, offered, seed):
    """
    Return (reply, chosen facts, problems): problems is [] when every check passed.

    A question that fails is written again once, with the problems listed.

    Raises:
        ModelReplyError: when the model gave no usable JSON object.
    """
    kind = seed["task_type"]
    task = {"type": kind, "guidance": LINKED_GUIDE[kind], "shared": seed["terms"],
            "facts": {label: fact["quote"] for label, fact in offered.items()}}
    user = json.dumps(task, ensure_ascii=False, indent=1)
    reply = ask_json(llm, LINKED["text"], user, REPLY_KEYS)
    chosen, problems = linked_problems(reply, offered, seed)
    if problems:
        again = (f"{user}\n\nYour last question failed these checks: {'; '.join(problems)}. "
                 "Write it again.")
        reply = ask_json(llm, LINKED["text"], again, REPLY_KEYS)
        chosen, problems = linked_problems(reply, offered, seed)
    return reply, chosen, problems


def linked_problems(reply, offered, seed):
    """Return (the chosen facts in label order, the problems of the reply as sentences)."""
    labels = reply.get("facts")
    if not isinstance(labels, list) or not labels or \
            not all(isinstance(label, str) and label.strip().upper() in offered
                    for label in labels):
        return [], [f"facts must list the labels of the facts used, from {sorted(offered)}"]
    labels = sorted({label.strip().upper() for label in labels})
    chosen = [offered[label] for label in labels]
    letters = LETTERS[:len(seed["passages"])]
    missing = [letter for letter in letters if not any(label[0] == letter for label in labels)]
    needed = MIN_GROUP if seed["task_type"] == "summary" else len(letters)
    problems = []
    if len(letters) - len(missing) < needed:
        problems.append(f"use a fact of every passage: none from {', '.join(missing)}"
                        if needed == len(letters) else
                        f"use facts of {needed} passages at least: none from {', '.join(missing)}")
    question = reply.get("question")
    if seed["task_type"] == "multi_hop" and isinstance(question, str) \
            and names_any(question, seed["terms"]):
        problems.append("the question writes the shared words, so one passage answers it: "
                        "ask through the fact of passage A instead")
    if seed["task_type"] in CONTRIBUTING:
        problems += _silent(labels, chosen, reply.get("required_facts"))
    most = len(letters) if seed["task_type"] == "summary" else 3
    return chosen, problems + question_problems(reply, [fact["quote"] for fact in chosen], most)


def _silent(labels, chosen, required):
    """A problem when the quotes of a passage hold none of the required facts."""
    if not isinstance(required, list) or not all(isinstance(fact, str) for fact in required):
        return []                         # question_problems() reports the bad list
    quiet = sorted({label[0] for label in labels} - {
        label[0] for label, fact in zip(labels, chosen)
        if any(fact_found(item, fact["quote"]) for item in required if item.strip())})
    if not quiet:
        return []
    return [f"each passage needs a required fact copied from its own fact: none from "
            f"{', '.join(quiet)}"]
