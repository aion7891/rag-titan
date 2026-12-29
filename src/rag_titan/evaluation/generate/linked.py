"""
Step B for questions that need several passages: comparison, multi-hop and summary.

    offered = offer_facts([facts_of_a, facts_of_b], ["arto kell"], used, rng)
    # {"A1": fact, "A2": fact, "B1": fact}
    reply, chosen, problems = write_linked(llm, offered, seed)

Code picks the facts the writer may use, up to 3 of each passage (generate/offer.py). The
writer says which ones its answer uses ("facts": ["A1", "B1"]); those become the
evidence, in passage order (for multi-hop in the writer's order: the first hop, then the
second, whichever passage it starts from). A writer that finds nothing sensible to ask (two
pages with nothing to compare) replies {"skip": true}: the seed is dropped, with no retry.
Code then checks that every passage gives a fact (a summary: 3 at least), that a multi-hop
question does not write the shared term (it would let one passage answer it alone) and takes
its required facts from its last hop only (not two things side by side), that every
passage of a comparison or summary holds a required fact (check 5 tests it again), and the
usual question checks. A summary may have one required fact per passage.
"""

import json

from rag_titan.evaluation.generate.checks import content_words, question_problems
from rag_titan.evaluation.generate.offer import LETTERS, names_any, offer_facts  # noqa: F401
from rag_titan.evaluation.generate.prompts import LINKED, LINKED_GUIDE
from rag_titan.evaluation.generate.relational import MIN_GROUP
from rag_titan.evaluation.runtime import ask_json
from rag_titan.evaluation.stages.answer_metrics import fact_found
from rag_titan.evaluation.verify.by_type import CONTRIBUTING

SKIPPED = "the writer found nothing of this type to ask across these passages"


def write_linked(llm, offered, seed, guidance=""):
    """
    Return (reply, chosen facts, problems): problems is [] when every check passed.
    guidance is the brief's block for the writer ("" without one).

    A question that fails is written again once, with the problems listed.

    Raises:
        ModelReplyError: when the model gave no usable JSON object.
    """
    kind = seed["task_type"]
    task = {"type": kind, "guidance": LINKED_GUIDE[kind], "shared": seed["terms"],
            "facts": {label: fact["quote"] for label, fact in offered.items()}}
    user = json.dumps(task, ensure_ascii=False, indent=1)
    instructions = LINKED["text"] + guidance
    reply = ask_json(llm, instructions, user)          # the keys are checked below
    if reply.get("skip") is True:
        return reply, [], [SKIPPED]
    chosen, problems = linked_problems(reply, offered, seed)
    if problems:
        again = (f"{user}\n\nYour last question failed these checks: {'; '.join(problems)}. "
                 "Write it again.")
        reply = ask_json(llm, instructions, again)
        if reply.get("skip") is True:
            return reply, [], [SKIPPED]
        chosen, problems = linked_problems(reply, offered, seed)
    return reply, chosen, problems


def linked_problems(reply, offered, seed):
    """
    Return (the chosen facts, the problems of the reply as sentences).

    The facts are in label order; for multi-hop in the order the writer listed them (its hops).
    A multi-hop reply loses the required facts that only repeat its question (_side_by_side).

    Args:
        reply: the writer's reply.
        offered: {label: fact} that the writer saw.
        seed: the seed: task_type, passages and shared terms.
    """
    labels = reply.get("facts")
    if not isinstance(labels, list) or not labels or \
            not all(isinstance(label, str) and label.strip().upper() in offered
                    for label in labels):
        return [], [f"facts must list the labels of the facts used, from {sorted(offered)}"]
    labels = list(dict.fromkeys(label.strip().upper() for label in labels))
    if seed["task_type"] != "multi_hop":
        labels.sort()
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
    if seed["task_type"] == "multi_hop":
        problems += _side_by_side(reply, labels, chosen, seed["terms"])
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


def _side_by_side(reply, labels, chosen, terms):
    """
    A problem when a multi-hop answer has a required fact that its last hop does not hold.

    The first hop only leads to the last passage, which gives the answer; a required fact from
    each passage ("the amber light ... and the green light") asks two things side by side. A
    first-hop fact that only repeats the question and the hidden shared term ("runs a small
    design studio in the town of Corrow" for "What is assembled in the town where Edda Dask runs
    a small design studio?") is given, not asked: it is taken out of the required facts.

    Args:
        reply: the writer's reply; its "required_facts" may lose the given facts.
        labels: the labels of the chosen facts, in the writer's (hop) order.
        chosen: the chosen facts, in the same order.
        terms: the shared terms of the seed.
    """
    required, question = reply.get("required_facts"), reply.get("question")
    if not isinstance(required, list) or not all(isinstance(fact, str) for fact in required) \
            or not isinstance(question, str):
        return []                         # question_problems() reports the bad reply
    last = [fact["quote"] for label, fact in zip(labels, chosen) if label[0] == labels[-1][0]]
    elsewhere = [item for item in required
                 if item.strip() and not any(fact_found(item, quote) for quote in last)]
    known = content_words(question) | {word for term in terms for word in content_words(term)}
    given = [item for item in elsewhere if content_words(item) <= known]
    reply["required_facts"] = [item for item in required if item not in given]
    asked = [item for item in elsewhere if item not in given]
    if not asked:
        return []
    return [f"a multi-hop answer comes from the passage of the last hop ({labels[-1][0]}) only; "
            f"{asked} asks two things side by side, not one through the other"]
