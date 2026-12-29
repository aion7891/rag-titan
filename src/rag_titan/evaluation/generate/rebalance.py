"""
Rebalance a run: top up the types that are short, harden easy questions, report what is left.

    stopped, rounds = top_up_rounds(passages, still_short, run_wave, seed=0)
    stopped = harden_easy(candidates, context, workers=1)
    difficulty_gaps(records)    # {"target": {"easy": 15, ...}, "short": {"hard": 4}}

Generated questions skew easy, and some types fail more often than others. The fix order of
the design (part 1.3):
1. Top up: up to TOP_UP_ROUNDS more rounds of seeds for the types still short (new passages,
   facts not used yet; the cache makes a repeated seed free).
2. Harden: an easy question (above the target share, the easiest first) is paraphrased away
   from the evidence's words; when the paraphrase passes its checks and the round trip and is
   no longer easy, it replaces the wording. The evidence and answer stay: they are verified.
3. Report the difficulty short of the target: some documents only have easy questions.
"""

from rag_titan.evaluation.generate.plan import make_plan, shares
from rag_titan.evaluation.generate.rewrites import paraphrase_candidate
from rag_titan.evaluation.generate.run_context import waves
from rag_titan.evaluation.stages.text import tokenize

DIFFICULTY_TARGET = {"easy": 0.30, "medium": 0.40, "hard": 0.30}
TOP_UP_ROUNDS = 2


def top_up_seeds(passages, short, seed):
    """
    Return new seeds for the types that are short (oversampled like the plan).

    Args:
        passages: every passage of the run, in document order.
        short: {task_type: how many questions are missing}.
        seed: the seed of this round ("<run seed>:top-up:<round>"), for new passages.
    """
    short = {kind: count for kind, count in short.items() if count > 0}
    if not short:
        return []
    plan = make_plan(passages, sum(short.values()), short, seed)
    # a relational type with too few links has its share moved: those seeds are not wanted
    return [item for item in plan["seeds"] if item["task_type"] in short]


def top_up_rounds(passages, still_short, run_wave, seed):
    """
    Run up to TOP_UP_ROUNDS rounds of new seeds while types are short; return (stopped, rounds).

    Args:
        passages: every passage of the run, in document order.
        still_short: a function returning {task_type: missing} now.
        run_wave: a function that writes and verifies a list of seeds; returns None or why the
            run stopped.
        seed: the run's seed.
    """
    rounds = 0
    while rounds < TOP_UP_ROUNDS:
        extra = top_up_seeds(passages, still_short(), f"{seed}:top-up:{rounds + 1}")
        if not extra:
            break
        rounds += 1
        stopped = run_wave(extra)
        if stopped:
            return stopped, rounds
    return None, rounds


def harden_easy(candidates, context, workers, target=DIFFICULTY_TARGET):
    """
    Paraphrase the easy questions above the target share; return None or why the run stopped.

    Every attempt is added to `candidates` ("hardened", or "drop" with the reason); a hardened
    question keeps its record, with the new wording and provenance["hardened_from"].

    Args:
        candidates: the run's candidates; accepted answerable ones are measured.
        context: the run context.
        workers: paraphrases asked at the same time.
        target: {level: share} of the difficulty.
    """
    pool = [c for c in candidates if c["decision"] == "accept"
            and c["record"].get("answerable") and not c.get("requested_style")]
    measured = [c for c in pool if c["record"].get("difficulty")]
    easy = sorted((c for c in measured if c["record"]["difficulty"] == "easy"),
                  key=lambda c: c["record"]["difficulty_score"])
    excess = len(easy) - shares(len(measured), target)["easy"] if measured else 0
    hardened = []

    def keep(result):
        source, attempt = result
        asked = source["record"]["question"]
        done = _replace(source, attempt, context)
        if done:
            hardened.append(source)
        candidates.append(_trail(source, attempt, done, asked))
    return waves(easy, lambda c: (c, paraphrase_candidate(c["record"], context)), workers,
                 lambda _: len(hardened) < excess, keep)


def _replace(source, attempt, context):
    """Put a paraphrase in place of an easy question's wording when it is no longer easy."""
    record = attempt["record"]
    if attempt["decision"] != "accept" or record["difficulty"] == "easy":
        return False
    wording = " ".join(tokenize(record["question"]))
    if wording in context["questions"]:
        return False
    context["questions"].add(wording)
    old = source["record"]
    source["record"] = {**old, "question": record["question"],
                        "difficulty": record["difficulty"],
                        "difficulty_score": record["difficulty_score"],
                        "provenance": {**old["provenance"], "hardened_from": old["question"]}}
    return True


def _trail(source, attempt, done, asked):
    """The candidate line of one hardening attempt on the question `asked`."""
    why = None if done else attempt["dropped_because"] or (
        "harden: the paraphrase is still easy, or a kept question has its wording")
    return {"passage": source.get("passage"), "requested_type": source["record"]["task_type"],
            "requested_style": "harden", "record": None,
            "decision": "hardened" if done else "drop", "question": asked,
            "dropped_because": why}


def difficulty_gaps(records, target=DIFFICULTY_TARGET):
    """{"target": {level: count}, "short": {level: missing}} of the records with a difficulty."""
    levels = [r["difficulty"] for r in records if r.get("difficulty") in target]
    if not levels:
        return {"target": {}, "short": {}}
    goal = shares(len(levels), target)
    return {"target": goal, "short": {level: goal[level] - levels.count(level)
                                      for level in target if levels.count(level) < goal[level]}}
