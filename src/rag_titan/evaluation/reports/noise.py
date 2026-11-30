"""
Regressions that are more than noise.

    found = regressions_beyond_noise(report, baseline)

find_regressions() compares two numbers. With 100 questions a 3 point drop can be luck:
other questions would have moved it the other way. When both reports keep the per-question
values behind a metric, the same questions are compared one by one (a paired bootstrap) and
a metric counts as worse only when it is worse by more than the tolerance AND the whole
range of the difference is on the worse side.

Used when at least 20 questions are in both reports. For a metric without per-question
values (latencies, chunking and embedding numbers) or with fewer shared questions, the
plain rule of find_regressions() applies, because noise cannot be measured.
"""

from rag_titan.evaluation.analysis.paired import paired_bootstrap
from rag_titan.evaluation.analysis.score_interval import source_column
from rag_titan.evaluation.reports.compare import (
    LATENCY_MIN_MS,
    LATENCY_SHARE,
    better_direction,
    find_regressions,
)

MIN_SHARED = 20


def compare_with_baseline(report, baseline, tolerance=0.02, latency_share=LATENCY_SHARE,
                          latency_min_ms=LATENCY_MIN_MS, confidence=0.95, resamples=1000,
                          seed=0):
    """
    Return {"regressions": [...], "within_noise": [...]}.

    "regressions" are the metrics worse than the baseline beyond the noise (as in
    find_regressions(), plus "basis": "paired" or "tolerance" and, when paired, the
    "interval" of the change). "within_noise" are the metrics that moved by more than the
    tolerance but not beyond the noise of the shared questions.
    """
    moved = find_regressions(report, baseline, tolerance, latency_share, latency_min_ms)
    result = {"regressions": [], "within_noise": []}
    for item in moved:
        verdict = _paired_verdict(report, baseline, item["metric"], confidence, resamples, seed)
        if verdict is None:
            result["regressions"].append({**item, "basis": "tolerance"})
        elif verdict["worse"]:
            result["regressions"].append({**item, "basis": "paired",
                                          "interval": verdict["interval"]})
        else:
            result["within_noise"].append({**item, "basis": "paired",
                                           "interval": verdict["interval"]})
    return result


def regressions_beyond_noise(report, baseline, **options):
    """Return only the regressions of compare_with_baseline() (see there for the options)."""
    return compare_with_baseline(report, baseline, **options)["regressions"]


def _paired_verdict(report, baseline, name, confidence, resamples, seed):
    """Return {"worse", "interval"} for one "stage.metric", or None when it cannot be paired."""
    stage, _, key = name.partition(".")
    now = per_question_values(report, stage, key)
    before = per_question_values(baseline, stage, key)
    if now is None or before is None:
        return None
    shared = sorted(set(now) & set(before), key=str)
    if len(shared) < MIN_SHARED:
        return None

    result = paired_bootstrap([before[i] for i in shared], [now[i] for i in shared],
                              confidence, resamples, seed)
    worse_verdict = "a better" if better_direction(name) == "higher" else "b better"
    return {"worse": result["verdict"] == worse_verdict, "interval": result["interval"]}


def per_question_values(report, stage, key):
    """
    Return {question id: value} behind a metric, or None when the metric is not
    the average of per-question values in this report.
    """
    source, column = source_column(stage, key)
    rows = (report.get(source) or {}).get("per_query") or []
    values = {row["query_id"]: row[column] for row in rows
              if column and _is_number(row.get(column))}
    result = report.get(stage) or {}
    reported = result.get("summary", result).get(key)
    if not values or not isinstance(reported, (int, float)):
        return None
    if abs(sum(values.values()) / len(values) - reported) > 1e-9:
        return None
    return values


def _is_number(value):
    """Return True for a real number (not None, not NaN)."""
    return isinstance(value, (int, float)) and value == value
