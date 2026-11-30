"""
Error ranges for the scorecard: how much could the overall score move with other questions?

    ranges = scorecard_intervals(report)
    ranges["scorecard.overall"]          # [71.2, 78.9]
    ranges["scorecard.stages.retrieval"]

The questions are drawn again with replacement, the same draw for every stage so that
questions hard for one stage stay hard for the next. For each draw the averaged metrics
of the stages are recomputed from the per-question rows of the report and the scorecard
is scored again. This is exact for metrics that are averages of per-question values; a
metric that is not (a latency percentile, a corpus-wide chunking number) stays at its
measured value, so the range shows the effect of the choice of questions only.
"""

import numpy as np

from rag_titan.evaluation.analysis.intervals import (
    check_confidence,
    check_resampling,
    percentile_range,
)
from rag_titan.evaluation.scoring.scorecard import ScoreAggregator
from rag_titan.evaluation.stages.reranking import SUMMARY_KEYS as RERANKING_COLUMNS

ROW_STAGES = ("retrieval", "reranking", "augmentation", "generation")
BLOCK = 2_000_000
# end-to-end metrics that are averages of columns the generation stage also keeps
END_TO_END_COLUMNS = {"answer_exact_match": "exact_match", "answer_f1": "answer_f1",
                      "task_success_rate": "task_success"}


def scorecard_intervals(report, scorer=None, confidence=0.95, resamples=1000, seed=0):
    """
    Return (ranges, note): ranges maps "scorecard.overall" and "scorecard.stages.<stage>"
    to [low, high] on the 0 to 100 scale; note says why it is empty, or None.

    Args:
        report: a report from RAGEvaluator.
        scorer: the ScoreAggregator the report was scored with (default weights if None).
        confidence: how sure the ranges should be (see bootstrap_interval()).
        resamples: how many times the questions are drawn again.
        seed: the random seed, for repeatable ranges.
    """
    check_confidence(confidence)
    check_resampling(resamples, seed)
    scorer = scorer or ScoreAggregator()
    ids = _question_ids(report)
    if len(ids) < 2:
        return {}, "too few questions for a score range"
    if _overall(scorer.evaluate(report)) != _overall(report.get("scorecard") or {}):
        return {}, "the report was scored with other settings: pass the same scorer"

    tables = _tables(report, ids)
    links = _links(report, tables)
    scores = {"scorecard.overall": []}
    block = max(1, BLOCK // len(ids))
    generator = np.random.default_rng(seed)
    left = resamples
    while left > 0:
        take = min(block, left)
        counts = generator.multinomial(len(ids), np.full(len(ids), 1 / len(ids)), size=take)
        for means in _draws(tables, counts):
            card = scorer.evaluate(_redrawn(report, links, means))
            _collect(scores, card)
        left -= take
    return {name: percentile_range(values, confidence)
            for name, values in scores.items() if values}, None


def _overall(card):
    """The overall score of a scorecard, or None."""
    return (card.get("overall") or {}).get("score")


def _question_ids(report):
    """Return the sorted ids of every question that has a per-question row."""
    ids = set()
    for stage in ROW_STAGES:
        ids |= {row["query_id"] for row in (report.get(stage) or {}).get("per_query") or []}
    return sorted(ids, key=str)


def _tables(report, ids):
    """Return {stage: {"rows": ids as numbers, "columns": names, "values": matrix with NaN}}."""
    position = {question: number for number, question in enumerate(ids)}
    tables = {}
    for stage in ROW_STAGES:
        rows = (report.get(stage) or {}).get("per_query") or []
        names = [key for key in (rows[0] if rows else {}) if key != "query_id"]
        values = np.array([[_number(row.get(name)) for name in names] for row in rows],
                          dtype=float).reshape(len(rows), len(names))
        tables[stage] = {"rows": np.array([position[row["query_id"]] for row in rows], dtype=int),
                         "columns": names, "values": values}
    return tables


def _number(value):
    """Return a real number as a float, and anything else as NaN."""
    ok = isinstance(value, (int, float)) and value == value
    return float(value) if ok else float("nan")


def _links(report, tables):
    """Return [(stage, summary key, source stage, column number)] of the averaged metrics."""
    links = []
    for stage in (*ROW_STAGES, "end_to_end"):
        result = report.get(stage)
        values = (result.get("summary", result) if isinstance(result, dict) else {})
        for key, value in values.items():
            source, column = source_column(stage, key)
            table = tables.get(source)
            if table is None or column not in table["columns"]:
                continue
            number = table["columns"].index(column)
            data = table["values"][:, number]
            if np.isfinite(data).any() and _number(value) == _number(value) and \
                    abs(np.nanmean(data) - value) < 1e-9:
                links.append((stage, key, source, number))
    return links


def source_column(stage, key):
    """Return (stage, column) holding the per-question values of a summary metric."""
    if stage == "reranking":
        return stage, RERANKING_COLUMNS.get(key, key)
    if stage == "end_to_end":
        return "generation", END_TO_END_COLUMNS.get(key)
    return stage, key


def _draws(tables, counts):
    """Yield, for each draw, {stage: the average of every column}."""
    averages = {}
    for stage, table in tables.items():
        if not len(table["rows"]):
            continue
        weights = counts[:, table["rows"]].astype(float)
        present = np.isfinite(table["values"])
        # inputs are bounded scores and counts; numpy on Apple's Accelerate BLAS warns
        # "overflow/divide by zero in matmul" for them anyway, so floating-point warnings
        # are off here. A question-less column gives NaN, which _redrawn() skips.
        with np.errstate(all="ignore"):
            averages[stage] = (weights @ np.where(present, table["values"], 0.0)) / \
                (weights @ present.astype(float))
    for draw in range(counts.shape[0]):
        yield {stage: matrix[draw] for stage, matrix in averages.items()}


def _redrawn(report, links, means):
    """Return the report with the averaged metrics replaced by the values of one draw."""
    updates = {}
    for stage, key, source, number in links:
        value = means[source][number]
        if np.isfinite(value):
            updates.setdefault(stage, {})[key] = float(value)
    redrawn = dict(report)
    for stage, changes in updates.items():
        result = report[stage]
        if "summary" in result:
            redrawn[stage] = {**result, "summary": {**result["summary"], **changes}}
        else:
            redrawn[stage] = {**result, **changes}
    return redrawn


def _collect(scores, card):
    """Add the overall and stage scores of one draw to the lists."""
    overall = _overall(card)
    if overall is not None:
        scores["scorecard.overall"].append(overall)
    for stage, entry in card["stages"].items():
        if entry.get("score") is not None:
            scores.setdefault(f"scorecard.stages.{stage}", []).append(entry["score"])
