"""
The unanswerable questions of a run: from the brief's Out of scope first, then near misses.

    stopped = unanswerable_waves(sources, context, workers, done, wanted, keep)

Without a brief (or with no Out of scope) every unanswerable question is a near miss of an
accepted one, as before. With Out of scope topics, up to half of them ask what people really
ask about those topics ("Is there a bonus for referring a friend?"); the same checks drop any
that a passage, or the verifier without documents, can answer.
"""

import math

from rag_titan.evaluation.generate.candidates import (
    out_of_scope_candidate,
    unanswerable_candidate,
)
from rag_titan.evaluation.generate.run_context import waves


def unanswerable_waves(sources, context, workers, done, wanted, keep):
    """
    Write and check the unanswerable questions; return why the run stopped, or None.

    Args:
        sources: the accepted records near misses are made from.
        context: the run context; context["out_of_scope"] holds the brief's topics.
        workers: questions asked at the same time.
        done: {task_type: accepted so far}, updated by keep.
        wanted: {task_type: wanted}.
        keep: keeps and counts a finished candidate.
    """
    topics = context.get("out_of_scope") or []
    stopped = None
    if topics:
        half = math.ceil(wanted["unanswerable"] / 2)
        stopped = waves(list(enumerate(topics)),
                        lambda item: out_of_scope_candidate(item[1], context), workers,
                        lambda item: done["unanswerable"] < half, keep)
    if not stopped:
        stopped = waves([(number, source) for number, source in enumerate(sources)],
                        lambda item: unanswerable_candidate(item[1], context), workers,
                        lambda item: done["unanswerable"] < wanted["unanswerable"], keep)
    return stopped
