"""
The analysis as a few lines of text, for the terminal and the top of a report.

    print(summarize(report, analysis))

    Overall 71 / 100 (Good)  [66 to 76]      100 questions
    Task success 0.68 [0.58 to 0.76]  (68 of 100)

    Where answers are lost (90 answerable questions)
      chunking 0.98 -> retrieval 0.81 -> reranking 1.00 -> context 0.99 -> generation 0.86

    Weakest areas
      1. task_type=multi_hop: 38 of 60 fail as RETRIEVAL_PARTIAL
           try: search more than once (rag_type="iterative" or "rag_fusion")
"""

import textwrap

from rag_titan.evaluation.analysis.advice import advice

# the funnel calls the stage "augmentation"; people say "context"
SHOWN = {"augmentation": "context"}
WORD_RULES = ("forbidden_claims", "required_facts", "answer_f1")
MOST_COMMON = 3
# longer lines are wrapped, so the text reads in a terminal and in a narrow page
WIDTH = 88


def summarize(report, analysis):
    """
    Return the text summary of an analysis.

    Args:
        report: the report the analysis belongs to (for the overall score).
        analysis: the dict made by analyze() (without its own "summary").
    """
    lines = _headline(report, analysis)
    lines += _funnel_lines(analysis)
    lines += _unanswerable_lines(analysis)
    lines += _weak_lines(analysis)
    caveat_lines = caveats(analysis)
    lines += ([""] + caveat_lines) if caveat_lines else []
    return "\n".join(_wrap(line) for line in lines if line is not None).rstrip()


def _wrap(line):
    """Wrap one line at WIDTH; the continuation lines are indented by 4 more spaces."""
    if len(line) <= WIDTH:
        return line
    indent = len(line) - len(line.lstrip())
    return textwrap.fill(line.strip(), width=WIDTH, initial_indent=" " * indent,
                         subsequent_indent=" " * (indent + 4))


def range_text(interval, digits=2):
    """Return "[low to high]" for an interval."""
    return f"[{interval[0]:.{digits}f} to {interval[1]:.{digits}f}]"


def _headline(report, analysis):
    """The overall score and the task success rate, each with its error range."""
    lines = []
    overall = ((report.get("scorecard") or {}).get("overall")) or {}
    questions = analysis["questions"]["total"]
    if overall.get("score") is not None:
        span = analysis["intervals"].get("scorecard.overall")
        shown = f"  {range_text(span, 0)}" if span else ""
        lines.append(f"Overall {overall['score']:.0f} / 100 ({overall['rating']}){shown}"
                     f"      {questions} questions")
    success = analysis["task_success"]
    if success:
        lines.append(f"Task success {success['rate']:.2f} {range_text(success['interval'])}"
                     f"  ({success['passed']} of {success['n']})")
    return lines


def _funnel_lines(analysis):
    """Where the answerable questions stop, and which stage costs the most."""
    rows = [row for row in analysis["funnel"] if row["rate"] is not None]
    if not rows:
        return []
    chain = " -> ".join(f"{SHOWN.get(row['stage'], row['stage'])} {row['rate']:.2f}"
                        for row in rows)
    lines = ["", f"Where answers are lost ({analysis['questions']['answerable']} "
                 "answerable questions)", f"  {chain}"]
    worst = max(rows, key=lambda row: row["lost"])
    if worst["lost"]:
        name = SHOWN.get(worst["stage"], worst["stage"])
        lines.append(f"  most lost at {name}: {worst['lost']} of "
                     f"{sum(row['lost'] for row in rows)} lost questions; a perfect {name} "
                     f"would lift success to {worst['if_perfect']:.2f}")
    return lines


def _unanswerable_lines(analysis):
    """Questions the documents cannot answer that were answered anyway."""
    part = analysis["unanswerable"]
    if not part or not part["answered"]:
        return []
    return ["", f"Unanswerable questions: {part['answered']} of {part['n']} answered anyway "
                f"(FALSE_ANSWER) {range_text(part['interval'])}"]


def _weak_lines(analysis):
    """The weakest areas: flagged cells, or else the most common failure codes."""
    cells = analysis["weakness_map"]
    if cells:
        lines = ["", "Weakest areas"]
        for number, cell in enumerate(cells[:MOST_COMMON], start=1):
            lines.append(f"  {number}. {cell['slice']}: {cell['count']} of {cell['n']} "
                         f"fail as {cell['code']}{_explains(cell)}")
            lines += _try_line(cell["try"], 7)
        return lines
    codes = list(analysis["codes"].items())[:MOST_COMMON]
    if not codes:
        return ["", "No question failed."]
    lines = ["", "Most common failures (no slice stands out)"]
    for code, count in codes:
        lines.append(f"  {code}: {count}")
    return lines + _try_line(advice(codes[0][0], None, None), 4)


def _explains(cell):
    """The note of a cell that also accounts for the failures of broader slices."""
    if not cell.get("also_explains"):
        return ""
    return f" (also accounts for the {cell['code']} failures of {', '.join(cell['also_explains'])})"


def _try_line(tip, indent):
    """The "try:" line of an advice, or nothing."""
    if not tip:
        return []
    return [f"{' ' * indent}try: {tip['general']} ({tip['rag_titan']})"]


def caveats(analysis):
    """Return what the numbers do not know, as sentences: word matching, gaps, unchecked labels."""
    lines = []
    decided = sum(count for rule, count in analysis["basis"].items() if rule in WORD_RULES)
    if decided:
        lines.append(f"Right or wrong was decided by word matching for {decided} of "
                     f"{analysis['questions']['total']} questions (no judge model).")
    if analysis["coarser"]:
        lines.append("Not checked, the pipeline gave no data: " + ", ".join(
            SHOWN.get(stage, stage) for stage in analysis["coarser"]) + ".")
    labels = analysis.get("labels")
    if labels and labels["validated"] < labels["questions"]:
        lines.append(f"Only {labels['validated']} of {labels['questions']} golden questions "
                     "were checked by a person: the labels may contain errors.")
    return lines + analysis["notes"]
