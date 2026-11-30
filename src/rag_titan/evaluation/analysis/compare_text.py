"""
The text table of compare_reports().

                      dense    hybrid   difference              verdict
    task_success      0.680    0.750    +0.070 [+0.010 to +0.130]  hybrid better
    p95 latency (ms)  1800     2100     +300                    slower
    By task_type (pass rate change, ranked slices): paraphrase +0.21, keyword +0.12
"""

VALUE_WIDTH = 10


def comparison_text(result):
    """Return the comparison as a small text table."""
    first, second = result["names"]
    width = max([len(row["metric"]) for row in result["rows"]] + [14]) + 2   # the metric column
    lines = [f"{'':<{width}}{first[:VALUE_WIDTH - 1]:>{VALUE_WIDTH}}"
             f"{second[:VALUE_WIDTH - 1]:>{VALUE_WIDTH}}   difference                 verdict"]
    for row in result["rows"]:
        lines.append(f"{row['metric']:<{width}}{_value(row['a'])}"
                     f"{_value(row['b'])}   {_difference(row):<27}{row['verdict'] or ''}")
    for key, rows in result["slices"].items():
        moved = [row for row in rows if round(row["change"], 2)][:5]
        shown = ", ".join(f"{_slice(key, row['value'])} {row['change']:+.2f}" for row in moved)
        lines.append(f"By {key} (pass rate change, slices of 30+ questions): "
                     f"{shown or 'no change'}")
    for row in result["rows"]:
        if row.get("p_value") is not None:
            p_value = "p < 0.001" if row["p_value"] < 0.001 else f"p = {row['p_value']:.3f}"
            lines.append(f"Task success, McNemar on {row['shared']} shared questions: {p_value}")
    return "\n".join(lines)


def _slice(key, value):
    """A slice value as a reader says it."""
    if key == "answerable":
        return {"True": "answerable", "False": "unanswerable"}.get(value, value)
    return value


def _value(value):
    """A value right-aligned in its column."""
    if value is None:
        return f"{'n/a':>{VALUE_WIDTH}}"
    text = f"{value:.3f}" if abs(value) < 10 else f"{value:.1f}"
    return f"{text:>{VALUE_WIDTH}}"


def _difference(row):
    """The difference, with its range when the comparison was paired."""
    if row["difference"] is None:
        return "n/a"
    size = max(abs(value) for value in (row["a"], row["b"]) if value is not None)
    digits = 3 if size < 10 else 1
    text = f"{row['difference']:+.{digits}f}"
    if row["interval"]:
        low, high = row["interval"]
        text += f" [{low:+.{digits}f} to {high:+.{digits}f}]"
    return text
