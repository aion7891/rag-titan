"""
The Markdown sections of an analysis: confidence, funnel, slices, weakness map, failed questions.

    lines = analysis_lines(report["analysis"])

Used by to_markdown() when a report has an "analysis" entry (see evaluation/analysis).
"""

from rag_titan.evaluation.analysis.text import SHOWN, caveats, range_text

# how many failed questions of each code the report lists
PER_CODE = 5
# how many slice tables and rows are written before the JSON report has to be read
MAX_SLICE_ROWS = 12
FIXED = "does not depend on the questions"
ANSWERABLE_TITLE = "Can the documents answer the question?"
ANSWERABLE_VALUES = {"True": "yes", "False": "no (the right reply is to decline)"}


def analysis_lines(analysis):
    """Return the Markdown lines of every section of an analysis."""
    lines = ["## Summary", "", "```text", analysis["summary"], "```", ""]
    lines += _confidence_lines(analysis)
    lines += _funnel_lines(analysis["funnel"])
    lines += _slice_lines(analysis["slices"])
    lines += _weakness_lines(analysis["weakness_map"])
    lines += _failed_lines(analysis["failures"], analysis["codes"])
    lines += _caveat_lines(analysis)
    return lines


def _confidence_lines(analysis):
    """Error ranges beside the headline numbers."""
    settings = analysis["settings"]
    lines = ["## Confidence", "",
             f"Ranges hold the true score with {settings['confidence']:.0%} confidence, "
             f"given only these {analysis['questions']['total']} questions.", "",
             "| Measure | Value | Range |", "|---|---:|---|"]
    success = analysis["task_success"]
    if success:
        lines.append(f"| Task success | {success['rate']:.3f} | "
                     f"{range_text(success['interval'], 3)} |")
    for name, span in analysis["intervals"].items():
        if name.startswith("scorecard."):
            label = name.replace("scorecard.stages.", "Score of ").replace(
                "scorecard.overall", "Overall score").replace("_", " ")
            shown = range_text(span, 1) if span[0] != span[1] else FIXED
            lines.append(f"| {label} | | {shown} |")
    for name in ("retrieval.recall_at_k", "retrieval.hit_at_k", "generation.answer_f1"):
        if name in analysis["intervals"]:
            lines.append(f"| {name} | | {range_text(analysis['intervals'][name], 3)} |")
    return lines + [""]


def _funnel_lines(funnel):
    """Where the answerable questions stop."""
    if not funnel:
        return []
    lines = ["## Where answers are lost", "",
             "| Stage | Reached | Kept | Lost | Rate | Success if perfect |",
             "|---|---:|---:|---:|---:|---:|"]
    for row in funnel:
        lines.append(f"| {SHOWN.get(row['stage'], row['stage'])} | {row['enter']} | {row['pass']} "
                     f"| {row['lost']} | {_rate(row['rate'])} | {_rate(row['if_perfect'])} |")
    return lines + [""]


def _slice_lines(slices):
    """One small table per metadata key; slices under 30 questions are marked."""
    lines = []
    for key, values in slices.items():
        title = ANSWERABLE_TITLE if key == "answerable" else f"By {key.replace('_', ' ')}"
        lines += [f"## {title}", "",
                  "| Value | Questions | Pass rate | Range |", "|---|---:|---:|---|"]
        for value, stats in list(values.items())[:MAX_SLICE_ROWS]:
            value = ANSWERABLE_VALUES.get(value, value) if key == "answerable" else value
            note = "" if stats["ranked"] else " *(under 30: not ranked)*"
            lines.append(f"| {value}{note} | {stats['n']} | {stats['pass_rate']:.2f} | "
                         f"{range_text(stats['interval'])} |")
        lines.append("")
    return lines


def _weakness_lines(cells):
    """The flagged (slice, failure) cells, largest excess first."""
    if not cells:
        return []
    lines = ["## Weakest areas", "",
             "| Slice | Failure | Count | z | Excess | What to try |",
             "|---|---|---:|---:|---:|---|"]
    for cell in cells:
        tip = cell["try"]
        text = f"{tip['general']} (`{tip['rag_titan']}`)" if tip else ""
        also = f" *(also accounts for the {cell['code']} failures of " \
               f"{', '.join(cell['also_explains'])})*" if cell.get("also_explains") else ""
        lines.append(f"| {cell['slice']}{also} | {cell['code']} | {cell['count']} of {cell['n']} | "
                     f"{cell['z']:.1f} | {cell['excess']:.1f} | {text} |")
    return lines + [""]


def _failed_lines(failures, codes):
    """The failed questions grouped by code, each with what was asked, expected and answered."""
    if not failures:
        return []
    lines = ["## Failed questions by cause", ""]
    for code, count in codes.items():
        lines += [f"### {code} ({count})", ""]
        shown = [item for item in failures if item["code"] == code][:PER_CODE]
        for item in shown:
            lines += _failure_item(item)
        if count > len(shown):
            lines.append(f"- ... and {count - len(shown)} more (see the JSON report)")
        lines.append("")
    return lines


def _failure_item(item):
    """One failed question as a bullet with indented details."""
    lines = [f"- `{item['id']}`: {item['question'] or '(no question text)'}"]
    for label, value in (("expected", item["expected"]), ("answered", item["answer"])):
        if value:
            lines.append(f"  - {label}: {value}")
    for quote in item["evidence"]:
        lines.append(f"  - evidence: {quote}")
    return lines


def _caveat_lines(analysis):
    """What the numbers do not know."""
    lines = caveats(analysis)
    return ["## Label and method caveats", ""] + [f"- {line}" for line in lines] + [""] \
        if lines else []


def _rate(value):
    """A rate as text, or a dash."""
    return "-" if value is None else f"{value:.2f}"
