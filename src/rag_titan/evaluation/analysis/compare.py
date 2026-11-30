"""
Compare two evaluations of the same golden questions: is B really better, or is it noise?

    result = compare_reports(dense, hybrid, names=["dense", "hybrid"])
    print(result["summary"])

Both setups answered the same questions, so each metric is compared question by question
(a paired bootstrap): the verdict names the better setup only when the whole range of the
difference is on one side of 0, and says "within noise" otherwise. Task success also gets
McNemar's test. Latency and cost have no per-question values: they get the plain difference.
"""

from rag_titan.evaluation.analysis.compare_text import comparison_text
from rag_titan.evaluation.analysis.paired import mcnemar, paired_bootstrap
from rag_titan.evaluation.reports.compare import better_direction, flatten
from rag_titan.evaluation.reports.noise import MIN_SHARED, per_question_values

METRICS = ["retrieval.recall_at_k", "retrieval.mrr_at_k", "reranking.ndcg_at_k",
           "augmentation.context_recall", "generation.answer_f1",
           "generation.required_fact_coverage", "end_to_end.p95_latency_ms",
           "end_to_end.mean_cost_usd"]


def compare_reports(a, b, names=("a", "b"), metrics=None, confidence=0.95, resamples=1000,
                    seed=0):
    """
    Return {"names", "rows", "slices", "summary"}: one row per metric found in both reports.

    Args:
        a: the first report (from evaluate_any() or RAGEvaluator).
        b: the second report, of the same golden questions.
        names: what to call the two setups, e.g. ["dense", "hybrid"].
        metrics: "stage.metric" names to compare; default the usual headline metrics.
        confidence: how sure the ranges should be (see bootstrap_interval()).
        resamples: how many times the questions are drawn again.
        seed: the random seed, for repeatable ranges.

    Each row has "metric", "a", "b", "difference" (b - a), "interval" (or None), "shared"
    (questions in both) and "verdict".
    """
    names = list(names)
    if len(names) != 2 or len(set(names)) != 2 or not all(isinstance(n, str) and n for n in names):
        raise ValueError(f"names must be two different texts, got {names!r}")
    settings = {"confidence": confidence, "resamples": resamples, "seed": seed}
    rows = [row for row in [_task_success_row(a, b, names, settings),
                            _overall_row(a, b)] if row]
    flat_a, flat_b = flatten(a), flatten(b)
    for name in metrics or METRICS:
        if name in flat_a and name in flat_b:
            rows.append(_metric_row(a, b, name, names, settings))
    result = {"names": names, "rows": rows, "slices": _slice_changes(a, b)}
    result["summary"] = comparison_text(result)
    return result


def _metric_row(a, b, name, names, settings):
    """One metric: both values, and the paired difference when per-question values exist."""
    stage, _, key = name.partition(".")
    before, now = flatten(a)[name], flatten(b)[name]
    row = {"metric": name, "a": before, "b": now, "difference": now - before,
           "interval": None, "shared": None, "verdict": None}
    direction = better_direction(name)
    values_a, values_b = per_question_values(a, stage, key), per_question_values(b, stage, key)
    if values_a is None or values_b is None or direction is None:
        row["verdict"] = _plain(name, now - before)
        return row
    shared = sorted(set(values_a) & set(values_b), key=str)
    row["shared"] = len(shared)
    if len(shared) < MIN_SHARED:
        row["verdict"] = f"too few shared questions ({len(shared)})"
        return row
    paired = paired_bootstrap([values_a[i] for i in shared], [values_b[i] for i in shared],
                              **settings)
    row.update(difference=paired["difference"], interval=paired["interval"],
               verdict=_verdict(paired["verdict"], direction, names))
    return row


def _task_success_row(a, b, names, settings):
    """Task success, paired on the questions whose result is known in both, with McNemar."""
    outcomes = [_outcomes(report) for report in (a, b)]
    if None in outcomes:
        return None
    shared = sorted(set(outcomes[0]) & set(outcomes[1]), key=str)
    row = {"metric": "task_success", "a": _rate(outcomes[0]), "b": _rate(outcomes[1]),
           "shared": len(shared), "interval": None, "p_value": None}
    row["difference"] = row["b"] - row["a"] if None not in (row["a"], row["b"]) else None
    if len(shared) < MIN_SHARED:
        row["verdict"] = f"too few shared questions ({len(shared)})"
        return row
    first, second = [[outcomes[n][i] for i in shared] for n in (0, 1)]
    paired = paired_bootstrap(first, second, **settings)
    row.update(difference=paired["difference"], interval=paired["interval"],
               p_value=mcnemar(first, second)["p_value"],
               verdict=_verdict(paired["verdict"], "higher", names))
    return row


def _overall_row(a, b):
    """The overall scorecard score of both, without a verdict (it is not per question)."""
    scores = [((report.get("scorecard") or {}).get("overall") or {}).get("score")
              for report in (a, b)]
    if None in scores:
        return None
    return {"metric": "overall_score", "a": scores[0], "b": scores[1],
            "difference": scores[1] - scores[0], "interval": None, "shared": None,
            "verdict": None}


def _outcomes(report):
    """{question id: passed} of the questions with a known result, or None without them."""
    listed = (report.get("analysis") or {}).get("outcomes")
    if listed is None:
        return None
    return {item["id"]: item["passed"] for item in listed if item["passed"] is not None}


def _rate(outcomes):
    """Share of passed questions, or None."""
    return sum(outcomes.values()) / len(outcomes) if outcomes else None


def _verdict(paired, direction, names):
    """Turn "b better" (b's mean is higher) into the name of the better setup."""
    if paired == "within noise":
        return "within noise"
    higher = names[1] if paired == "b better" else names[0]
    lower = names[0] if paired == "b better" else names[1]
    return f"{higher if direction == 'higher' else lower} better"


def _plain(name, difference):
    """A metric without per-question values: say only which way it moved."""
    if not difference:
        return "same"
    if name.endswith("latency_ms"):
        return "slower" if difference > 0 else "faster"
    return "higher" if difference > 0 else "lower"


def _slice_changes(a, b):
    """{key: [{"value", "a", "b", "change", "n"}]} for slices ranked (30+) in both reports."""
    slices = [(report.get("analysis") or {}).get("slices") or {} for report in (a, b)]
    changes = {}
    for key in sorted(set(slices[0]) & set(slices[1])):
        rows = []
        for value, first in slices[0][key].items():
            second = slices[1][key].get(value)
            if second and first["ranked"] and second["ranked"]:
                rows.append({"value": value, "a": first["pass_rate"], "b": second["pass_rate"],
                             "change": second["pass_rate"] - first["pass_rate"],
                             "n": min(first["n"], second["n"])})
        if rows:
            changes[key] = sorted(rows, key=lambda row: -abs(row["change"]))
    return changes
