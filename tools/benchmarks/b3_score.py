"""
Score the golden judge on B3's records: clean ones must pass, planted errors must not.

    numbers = score_b3(records, truth)        # records carry validation.judge
    print("\n".join(report_lines(numbers)))

caught: a planted record that did not pass (fix, or unsure: a person looks at it). right check:
the check its kind should fail is among the judge's reasons. false alarm: a clean record the
judge wants fixed. Every share comes with its 95% range (Wilson), as the sets are small.
"""

import math

from b3_mutate import KINDS


def score_b3(records, truth):
    """
    Return {"rows", "clean", "planted", "kinds"}.

    Args:
        records: the B3 records with their validation.judge blocks.
        truth: {record id: {"kind", "check"}} of b3_mutate.b3_records.
    """
    rows = []
    for record in records:
        judge = record["validation"]["judge"]
        expected = truth[record["id"]]
        failed = [reason["check"] for reason in judge["reasons"]]
        rows.append({"id": record["id"], "kind": expected["kind"], "status": judge["status"],
                     "right_check": expected["check"] in failed if expected["check"] else None,
                     "by_code": judge["decided_by"].get(expected["check"]) == "code"
                     if expected["check"] else None,
                     "reasons": [f"{reason['check']}: {reason['reason']}"
                                 for reason in judge["reasons"]]})
    clean = [row for row in rows if row["kind"] == "clean"]
    planted = [row for row in rows if row["kind"] != "clean"]
    kinds = {kind: _kind([row for row in planted if row["kind"] == kind]) for kind in KINDS}
    return {"rows": rows, "clean": _counts(clean), "planted": _counts(planted), "kinds": kinds}


def _counts(rows):
    """{"total", "pass", "fix", "unsure"} of the rows."""
    return {"total": len(rows), **{status: sum(row["status"] == status for row in rows)
                                   for status in ("pass", "fix", "unsure")}}


def _kind(rows):
    """The counts of one kind of planted error, with the right-check and by-code counts."""
    return {**_counts(rows), "right_check": sum(row["right_check"] is True for row in rows),
            "by_code": sum(row["by_code"] is True for row in rows)}


def wilson(right, total, z=1.96):
    """The 95% range (low, high) of a share right/total."""
    if not total:
        return 0.0, 0.0
    share = right / total
    middle = (share + z * z / (2 * total)) / (1 + z * z / total)
    half = z * math.sqrt(share * (1 - share) / total + z * z / (4 * total * total)) \
        / (1 + z * z / total)
    return max(0.0, middle - half), min(1.0, middle + half)


def share(right, total):
    """"66/72 = 91.7% (95%: 83.0-96.2%)"."""
    if not total:
        return "0/0"
    low, high = wilson(right, total)
    return f"{right}/{total} = {right / total:.1%} (95%: {low:.1%}-{high:.1%})"


def report_lines(numbers, about=""):
    """
    The printed B3 report.

    Args:
        numbers: a score_b3() result.
        about: one line on the models and the time, or "".
    """
    clean, planted = numbers["clean"], numbers["planted"]
    caught = planted["fix"] + planted["unsure"]
    lines = ["B3: is the golden judge right?" + (f" ({about})" if about else ""),
             f"Clean records pass:        {share(clean['pass'], clean['total'])}",
             f"  false alarms (fix):      {share(clean['fix'], clean['total'])}",
             f"  sent to a person:        {share(clean['unsure'], clean['total'])}",
             f"Planted errors caught:     {share(caught, planted['total'])}",
             f"  of them unsure:          {planted['unsure']}",
             "  kind                caught   right check   by code   unsure"]
    for kind, count in numbers["kinds"].items():
        lines.append(f"  {kind:<19} {count['fix'] + count['unsure']}/{count['total']:<6} "
                     f"{count['right_check']}/{count['total']:<11} {count['by_code']:<9} "
                     f"{count['unsure']}")
    missed = [row for row in numbers["rows"] if row["kind"] != "clean" and row["status"] == "pass"]
    alarms = [row for row in numbers["rows"] if row["kind"] == "clean" and row["status"] != "pass"]
    lines += [f"Missed: {row['id']}" for row in missed]
    lines += [f"Flagged clean ({row['status']}): {row['id']}: {'; '.join(row['reasons'])[:200]}"
              for row in alarms]
    return lines
