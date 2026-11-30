"""
The funnel: where do the answerable questions stop?

    rows = build_funnel(records)
    for row in rows:
        print(row["stage"], row["enter"], row["pass"], row["rate"])

Each row counts the questions that reached a stage and the ones it kept. The rates
multiply: success = chunking x retrieval x reranking x context x generation. The
stage with the lowest rate is not always the biggest problem (a stage that many
questions reach can lose more), so each row also gives the success rate you would
get if that stage were perfect.

A stage the pipeline did not report is left out, and its questions pass through it
untouched; "unchecked" says how many.
"""

# (funnel stage, the failure codes that lose a question there), in pipeline order;
# an embedding miss is a loss at retrieval: the search is where the question is lost
STAGES = [
    ("chunking", ("CHUNKING_SPLIT",)),
    ("retrieval", ("EMBEDDING_MISS", "RETRIEVAL_MISS", "RETRIEVAL_PARTIAL")),
    ("reranking", ("RERANK_DROP",)),
    ("augmentation", ("CONTEXT_DROP",)),
]


def build_funnel(records):
    """
    Return one row per stage that has data: {"stage", "enter", "pass", "lost", "rate",
    "correct_anyway", "if_perfect", "unchecked"}, then a final "generation" row.

    Args:
        records: the output of attribute_failures().

    Only answerable questions count. "correct_anyway" is how many of the lost ones were
    answered correctly all the same: many of them mean the labels are incomplete.
    """
    reaching = [record for record in records if record["answerable"]]
    rows = []
    for stage, codes in STAGES:
        row, reaching = _stage_row(stage, codes, reaching)
        if row is not None:
            rows.append(row)
    rows.append(_generation_row(reaching))
    _add_if_perfect(rows)
    return [row for row in rows if row["enter"]]


def _stage_row(stage, codes, reaching):
    """Return (the row of one stage, the questions that go on to the next stage)."""
    observed = [record for record in reaching if _observed(record, stage)]
    if not observed:
        return None, reaching
    lost = [record for record in observed if record["evidence_lost"] in codes]
    lost_ids = {record["id"] for record in lost}
    row = {"stage": stage, "enter": len(observed), "pass": len(observed) - len(lost),
           "lost": len(lost), "rate": (len(observed) - len(lost)) / len(observed),
           "correct_anyway": sum(record["outcome"] is True for record in lost),
           "unchecked": len(reaching) - len(observed)}
    return row, [record for record in reaching if record["id"] not in lost_ids]


def _generation_row(reaching):
    """The last row: of the questions whose evidence reached the model, how many were right."""
    known = [record for record in reaching if record["outcome"] is not None]
    right = sum(record["outcome"] is True for record in known)
    return {"stage": "generation", "enter": len(known), "pass": right, "lost": len(known) - right,
            "rate": right / len(known) if known else None, "correct_anyway": 0,
            "unchecked": len(reaching) - len(known)}


def _observed(record, stage):
    """Return True when the pipeline gave data for this stage for this question."""
    return stage not in record["skipped"]


def _add_if_perfect(rows):
    """Add the success rate you would get if a stage never lost a question (the others as is)."""
    for row in rows:
        others = 1.0
        for other in rows:
            if other is not row and other["rate"] is not None:
                others *= other["rate"]
        row["if_perfect"] = others if row["rate"] is not None else None
