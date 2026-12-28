"""
B2's numbers: does the checker accept what people labelled, and reject what was corrupted?

    numbers = b2_numbers(rows)     # rows: {"human", "decision", "confidence", "facts_agree", ...}

Targets (design, B2): human records accepted 90% or more, corrupted records rejected (not
accepted) 95% or more, and per confidence band the share that is right within 5 points.
"facts_agree" is the round trip judged by the required facts alone, without the F1 0.5
floor: it says what that floor costs on the short answers people write.
"""

BANDS = [(0.0, 0.6, "below 0.6"), (0.6, 0.9, "0.6 to 0.9"), (0.9, 1.01, "0.9 and above")]


def pair(rows, test):
    """(how many rows pass the test, how many rows)."""
    return sum(bool(test(row)) for row in rows), len(rows)


def b2_numbers(rows):
    """The B2 table from one row per checked record."""
    human = [row for row in rows if row["human"]]
    corrupted = [row for row in rows if not row["human"]]
    numbers = {
        "human_accepted": pair(human, lambda r: r["decision"] == "accept"),
        "human_kept": pair(human, lambda r: r["decision"] in ("accept", "review")),
        "human_facts_agree": pair(human, lambda r: r["facts_agree"]),
        "human_parametric": pair(human, lambda r: "parametric" in r["tags"]),
        "corrupted_rejected": pair(corrupted, lambda r: r["decision"] != "accept"),
        "corrupted_dropped": pair(corrupted, lambda r: r["decision"] == "drop"),
        "corrupted_facts_agree": pair(corrupted, lambda r: r["facts_agree"]),
        "by_corruption": {},
        "calibration": [],
    }
    for kind in sorted({row["corruption"] for row in corrupted}):
        of_kind = [row for row in corrupted if row["corruption"] == kind]
        numbers["by_corruption"][kind] = pair(of_kind, lambda r: r["decision"] != "accept")
    for low, high, name in BANDS:
        band = [row for row in rows if low <= row["confidence"] < high]
        numbers["calibration"].append({"band": name, "records": len(band),
                                       "right": sum(row["human"] for row in band)})
    return numbers
