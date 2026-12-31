"""
analyze(): everything the evaluation can say about a report beyond its averages.

    report["analysis"] = analyze(report, data, golden="golden.json", k=5)

It reads the report and the evaluator's input and never changes a score. It adds:
    task_success     the pass rate of all questions with an error range
    outcomes         passed, failed or unknown for every question (compare_reports() pairs them)
    critical         how the critical questions did (None when none is marked)
    intervals        an error range for every averaged metric and for the scorecard
    codes, failures  a failure code for every failed question
    funnel           where the answerable questions stop, stage by stage
    unanswerable     how many questions the documents cannot answer were answered anyway
    slices           pass rate by question type, difficulty, topic, style
    weakness_map     the (slice, failure code) cells that fail clearly more than the rest
"""

from rag_titan.evaluation.analysis.attribution import attribute_failures
from rag_titan.evaluation.analysis.funnel import build_funnel
from rag_titan.evaluation.analysis.intervals import (
    bootstrap_interval,
    check_confidence,
    check_resampling,
    wilson_interval,
)
from rag_titan.evaluation.analysis.score_interval import ROW_STAGES, scorecard_intervals
from rag_titan.evaluation.analysis.slices import build_slices, known, question_metadata
from rag_titan.evaluation.analysis.text import summarize
from rag_titan.evaluation.analysis.weakness import weakness_map
from rag_titan.evaluation.critical import critical_results
from rag_titan.evaluation.golden import load_golden

# per-question columns that are not scores
SKIP_COLUMNS = {"query_id", "latency_ms", "context_tokens"}


def analyze(report, data, golden=None, k=5, scorer=None, keys=None, confidence=0.95,
            resamples=1000, seed=0, complete_chunks=True):
    """
    Return the analysis of a report.

    Args:
        report: a report from RAGEvaluator.
        data: the input that made the report ("queries", "chunks", "documents", ...).
        golden: the golden questions (path or list) whose metadata (task_type, difficulty,
            topic, style) makes the slices. Without it only metadata on the queries is used.
        k: the k the report was made with.
        scorer: the ScoreAggregator the report was scored with, when it is not the default.
        keys: the metadata keys to slice by; default every key the questions have.
        confidence: how sure the error ranges should be (see bootstrap_interval()).
        resamples: how many times the questions are drawn again for a range.
        seed: the random seed, for repeatable ranges.
        complete_chunks: False when data["chunks"] are only the chunks the pipeline returned:
            the chunking check is then skipped (see attribute_failures()).
    """
    check_confidence(confidence)
    check_resampling(resamples, seed)
    queries = data.get("queries") or []
    records = attribute_failures(report, data, k, complete_chunks)
    golden = load_golden(golden) if golden else None
    metadata = question_metadata(golden, queries)
    ranges, note = scorecard_intervals(report, scorer, confidence, resamples, seed)
    intervals = {**metric_intervals(report, confidence, resamples, seed), **ranges}

    analysis = {
        "questions": _counts(records),
        "task_success": _task_success(records, confidence),
        "basis": _basis(records),
        "intervals": intervals,
        "codes": _codes(records),
        "failures": _failures(records, queries),
        "funnel": build_funnel(records),
        "unanswerable": _unanswerable(records, confidence),
        "slices": build_slices(records, metadata, keys, confidence),
        "weakness_map": weakness_map(records, metadata, keys),
        "coarser": _coarser(records),
        "labels": _labels(golden),
        # per question: passed (True), failed (False) or unknown (None), to compare two runs
        "outcomes": [{"id": r["id"], "passed": False if r["code"] else r["outcome"]}
                     for r in records],
        "notes": [note] if note else [],
        "settings": {"confidence": confidence, "resamples": resamples, "seed": seed, "k": k},
    }
    analysis["critical"] = critical_results(golden, analysis["outcomes"])   # the release gate
    analysis["summary"] = summarize(report, analysis)
    return analysis


def metric_intervals(report, confidence=0.95, resamples=1000, seed=0):
    """Return {"stage.metric": [low, high]} for every score the report keeps per question."""
    ranges = {}
    for stage in ROW_STAGES:
        rows = (report.get(stage) or {}).get("per_query") or []
        names = {key for row in rows for key in row} - SKIP_COLUMNS
        for name in sorted(names):
            values = [row[name] for row in rows if _is_number(row.get(name))]
            if len(values) >= 2:
                ranges[f"{stage}.{name}"] = bootstrap_interval(values, confidence, resamples, seed)
    return ranges


def _is_number(value):
    """Return True for a real number (True and False count as 1 and 0)."""
    return isinstance(value, (int, float)) and value == value


def _counts(records):
    """Return how many questions there are, by kind and by known result."""
    answerable = sum(record["answerable"] for record in records)
    return {"total": len(records), "answerable": answerable,
            "unanswerable": len(records) - answerable, "known": len(known(records)),
            "failed": sum(bool(record["code"]) for record in records)}


def _task_success(records, confidence):
    """Return the pass rate of the questions with a known result, with its error range."""
    rows = known(records)
    passed = sum(not record["code"] for record in rows)
    if not rows:
        return None
    return {"rate": passed / len(rows), "passed": passed, "n": len(rows),
            "interval": wilson_interval(passed, len(rows), confidence)}


def _basis(records):
    """Return {rule: how many questions it decided}: which rule said an answer is right."""
    counts = {}
    for record in records:
        counts[record["basis"] or "unknown"] = counts.get(record["basis"] or "unknown", 0) + 1
    return counts


def _codes(records):
    """Return {failure code: count}, most common first."""
    counts = {}
    for record in records:
        if record["code"]:
            counts[record["code"]] = counts.get(record["code"], 0) + 1
    return dict(sorted(counts.items(), key=lambda pair: -pair[1]))


def _unanswerable(records, confidence):
    """How many questions the documents cannot answer were answered anyway (None if none)."""
    rows = [record for record in records if not record["answerable"]
            and record["outcome"] is not None]
    if not rows:
        return None
    answered = sum(record["outcome"] is False for record in rows)
    return {"n": len(rows), "answered": answered, "rate": answered / len(rows),
            "interval": wilson_interval(answered, len(rows), confidence)}


def _failures(records, queries):
    """The failed questions with what a person needs to see: question, expected, actual."""
    by_id = {query["id"]: query for query in queries}
    failures = []
    for record in records:
        if not record["code"]:
            continue
        query = by_id.get(record["id"], {})
        failures.append({"id": record["id"], "code": record["code"], "stage": record["stage"],
                         "question": _short(query.get("text")),
                         "expected": _short(query.get("expected_answer")),
                         "answer": _short(query.get("answer")),
                         "evidence": [_short(item) for item in _quotes(query)]})
    return failures


def _quotes(query):
    """The gold evidence of a query as text, at most two items."""
    items = query.get("expected_evidence") or []
    return [item if isinstance(item, str) else item.get("quote") for item in items[:2]
            if isinstance(item, str) or item.get("quote")]


def _short(value, size=160):
    """A value as text of at most `size` characters, or None."""
    if value is None:
        return None
    text = " ".join(str(value).split())
    return text if len(text) <= size else text[:size - 3] + "..."


def _labels(golden):
    """How many golden questions a person has checked, or None without a golden set."""
    if not golden:
        return None
    return {"questions": len(golden),
            "validated": sum(record.get("validated") is True for record in golden)}


def _coarser(records):
    """Return the stages the pipeline gave no data for, for any answerable question."""
    stages = [record["skipped"] for record in records if record["answerable"]]
    return sorted(set.intersection(*map(set, stages))) if stages else []
