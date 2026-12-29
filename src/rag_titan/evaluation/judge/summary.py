"""
The summary of a golden judge run, and the lines it prints.

    summary = summarize(entries, run)
    print("\n".join(summary_lines(summary, "golden.json")))

    Golden judge: 24 records (20 judged now, 4 unchanged)
      pass 16 · fix 6 · unsure 2
      decided by: code 112 · judges 70 · adjudicator 8 · unsure 2
      problems: faithfulness 3 · correctness 2 · clear_question 1
      ...
"""

from rag_titan.evaluation.judge.rules import CHECKS
from rag_titan.evaluation.judge.scores import record_score

STATUSES = ("pass", "fix", "unsure")
DECIDERS = ("code", "judges", "adjudicator", "unsure")


def summarize(entries, run):
    """
    Count what the verdicts say.

    Args:
        entries: {record id: verdict entry} of every record of the set.
        run: {"judged": ids judged now, "models": {role: model id}, "calls": {model id:
            stats}, "warnings": [texts], "stopped": None or why the run stopped}.
    """
    verdicts = list(entries.values())
    decided = [by for entry in verdicts for by in entry["decided_by"].values()]
    problems = {}
    for entry in verdicts:
        for reason in entry["reasons"]:
            problems[reason["check"]] = problems.get(reason["check"], 0) + 1
    scores = {}
    for name in CHECKS:
        values = [entry["scores"].get(name) for entry in verdicts]
        numbers = [value for value in values if isinstance(value, float)]
        if numbers:
            scores[name] = round(sum(numbers) / len(numbers), 3)
    return {"records": len(verdicts), "judged": len(run["judged"]),
            "status": {name: sum(entry["status"] == name for entry in verdicts)
                       for name in STATUSES},
            "decided_by": {name: decided.count(name) for name in DECIDERS},
            "problems": dict(sorted(problems.items(), key=lambda item: -item[1])),
            "scores": scores, "score": record_score(scores),
            "models": dict(run["models"]), "calls": dict(run["calls"]),
            "warnings": list(run["warnings"]), "stopped": run.get("stopped")}


def summary_lines(summary, path=None):
    """
    The printed summary.

    Args:
        summary: a summarize() result.
        path: the golden file, for the next-step line; None leaves it out.
    """
    unchanged = summary["records"] - summary["judged"]
    lines = [f"Golden judge: {summary['records']} records ({summary['judged']} judged now, "
             f"{unchanged} unchanged)",
             "  " + " · ".join(f"{name} {count}" for name, count in summary["status"].items()),
             "  decided by: " + " · ".join(f"{name} {count}" for name, count
                                           in summary["decided_by"].items() if count)]
    if summary["problems"]:
        lines.append("  problems: " + " · ".join(f"{name} {count}" for name, count
                                                 in summary["problems"].items()))
    if summary["scores"]:
        lines.append("  average scores: " + " · ".join(
            f"{name} {value:.2f}" for name, value in summary["scores"].items()))
    lines.append("  models: " + _models(summary["models"]))
    lines.append("  calls: " + " · ".join(
        f"{model} {stats.get('calls', 0)} ({stats.get('cached', 0)} cached)"
        for model, stats in summary["calls"].items()))
    lines += [f"  Warning: {text}" for text in summary["warnings"]]
    if summary["stopped"]:
        lines.append(f"  Stopped: {summary['stopped']}. The replies so far are kept: run the "
                     "same command again to go on.")
    elif path and (summary["status"]["fix"] or summary["status"]["unsure"]):
        lines.append(f"Next: rag-titan golden review {path}  (unsure and fix come first)")
    return lines


def _models(models):
    """"judge gemma4:latest@..., reviewer ..., adjudicator = judge"."""
    shown = []
    for role, model in models.items():
        same = role == "adjudicator" and model == models.get("judge")
        shown.append(f"{role} = judge" if same else f"{role} {model}")
    return ", ".join(shown)
