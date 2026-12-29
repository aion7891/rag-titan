"""
Step C of a run: rewrite accepted questions in the other styles (generate/styles.py).

    stopped = rewrite_stage(candidates, {"paraphrase": 8, "keyword": 5, "noisy": 2}, context,
                            workers=1, seed=0)

A rewrite is a copy of an accepted answerable question with another wording: the same answer,
evidence and labels, a "style", and provenance.variant_of the original's id. Each original gets
at most one rewrite of each style. Keyword and noisy rewrites are made by code and accepted; a
paraphrase is written by the generator, checked by code, and must pass the round trip again.
"""

import json
import random

from rag_titan.evaluation.generate.difficulty import difficulty
from rag_titan.evaluation.generate.prompts import PARAPHRASE
from rag_titan.evaluation.generate.run_context import waves
from rag_titan.evaluation.generate.styles import (
    REWRITES,
    avoid_words,
    keyword_style,
    noisy_style,
    paraphrase_problems,
)
from rag_titan.evaluation.runtime import ModelReplyError, ask_json
from rag_titan.evaluation.stages.text import tokenize
from rag_titan.evaluation.verify.answers import round_trip


def rewrite_stage(candidates, wanted, context, workers, seed):
    """
    Add the rewrite candidates to `candidates`; return None, or why the run stopped.

    Args:
        candidates: the run's candidates so far; accepted answerable ones are the originals.
        wanted: {style: how many rewrites}.
        context: the run context (run_context.make_context()).
        workers: paraphrases asked at the same time.
        seed: the run's seed, for a repeatable choice of originals and typos.
    """
    originals = [c["record"] for c in candidates if c["decision"] == "accept"
                 and c["record"].get("answerable") and not c.get("requested_style")]
    done = {style: 0 for style in wanted}
    for style in [style for style in REWRITES if wanted.get(style)]:
        pool = list(originals)
        random.Random(f"{seed}:{style}").shuffle(pool)

        def work(original, style=style):
            if style == "paraphrase":
                return paraphrase_candidate(original, context)
            rng = random.Random(f"{seed}:{original['id']}")
            return code_candidate(original, style, context, rng)

        def keep(candidate, style=style):
            _keep(candidate, done, wanted[style], candidates, context)
        stopped = waves(pool, work, workers, lambda _, style=style: done[style] < wanted[style],
                        keep)
        if stopped:
            return stopped
    return None


def code_candidate(original, style, context, rng):
    """A keyword or noisy rewrite, made by code."""
    question = keyword_style(original["question"]) if style == "keyword" else \
        noisy_style(original["question"], rng)
    if question is None:
        return _candidate(original, style, None, f"{style}: the question is too short for it")
    return _candidate(original, style, rewritten(original, question, style, context["index"]))


def paraphrase_candidate(original, context):
    """A paraphrase by the generator: code checks (one retry), then the round trip."""
    quotes = [item["quote"] for item in original["expected_evidence"]]
    avoid = avoid_words(original["question"], quotes)
    if not avoid:
        return _candidate(original, "paraphrase", None,
                          "paraphrase: the question shares no word with its evidence")
    terms = original["provenance"].get("shared_terms") or []
    user = json.dumps({"question": original["question"], "avoid": avoid}, ensure_ascii=False)
    try:
        question, problems = _reworded(context["generator"], user, original, quotes, terms,
                                       context.get("guidance", {}).get("paraphrase", ""))
        if problems:
            return _candidate(original, "paraphrase", None, f"code checks: {problems[0]}")
        record = rewritten(original, question, "paraphrase", context["index"])
        if not round_trip(context["verifier"], record)["agree"]:
            return _candidate(original, "paraphrase", None,
                              "round trip: the evidence does not answer the paraphrase the same")
    except ModelReplyError as error:
        return _candidate(original, "paraphrase", None, f"model reply: {error}")
    return _candidate(original, "paraphrase", record)


def _reworded(llm, user, original, quotes, terms, guidance=""):
    """(the paraphrase, its problems): asked once, and again once with the problems listed."""
    instructions = PARAPHRASE["text"] + guidance
    question = str(ask_json(llm, instructions, user, ["question"])["question"]).strip()
    problems = paraphrase_problems(original["question"], question, quotes, terms)
    if problems:
        again = f"{user}\n\nYour last question failed these checks: {'; '.join(problems)}."
        question = str(ask_json(llm, instructions, again, ["question"])["question"]).strip()
        problems = paraphrase_problems(original["question"], question, quotes, terms)
    return question, problems


def rewritten(original, question, style, index):
    """The record of a rewrite: the original's labels, the new wording, its own difficulty."""
    record = {**original, "id": None, "question": question, "style": style,
              "provenance": {**original["provenance"], "variant_of": original["id"],
                             "rewrite": style}}
    measured = difficulty(record, index)
    return {**record, "difficulty": measured["difficulty"],
            "difficulty_score": measured["difficulty_score"]}


def _candidate(original, style, record, why=None):
    """A rewrite candidate: accepted with its record, or dropped with the reason."""
    confidence = original.get("validation", {}).get("confidence", 0.0) if record else 0.0
    return {"passage": None, "requested_type": original["task_type"], "requested_style": style,
            "variant_of": original["id"], "record": record,
            "decision": "accept" if record else "drop", "confidence": confidence,
            "dropped_because": why}


def _keep(candidate, done, wanted, candidates, context):
    """Keep a rewrite: a wording already in the set is a duplicate, one too many a surplus."""
    candidates.append(candidate)
    if candidate["decision"] != "accept":
        return
    style = candidate["requested_style"]
    wording = " ".join(tokenize(candidate["record"]["question"]))
    if wording in context["questions"]:
        candidate.update(decision="drop",
                         dropped_because="duplicate: a kept question has the same wording")
    elif done[style] >= wanted:
        candidate.update(decision="surplus", dropped_because=f"surplus: enough {style} rewrites")
    else:
        context["questions"].add(wording)
        done[style] += 1
