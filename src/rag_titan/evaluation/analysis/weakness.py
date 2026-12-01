"""
The weakness map: which kind of question fails in which way.

    cells = weakness_map(records, metadata)
    cells[0]    # {"slice": "task_type=multi_hop", "code": "RETRIEVAL_PARTIAL", "count": 38,
                #  "n": 60, "z": 8.9, "excess": 33.0, "try": {...}}

Every failure code is counted inside every slice and compared with the rest of the
questions. A cell is flagged when its failure rate is clearly higher than the rest's:

    z = (p1 - p2) / sqrt(p (1 - p) (1/n1 + 1/n2))

with p1 and n1 for the slice, p2 and n2 for the other questions and p for all of them.
z above 2.6 (about the 0.5% level) flags a cell; the strict line keeps false alarms down
when many cells are tested. Cells are listed by excess failures, n1 (p1 - p2), so the
largest real problem comes first. Not flagged: a slice or a rest of fewer than 30
questions, and a cell with fewer than 5 failures: with so few the z score is noise.
"""

from math import sqrt

from rag_titan.evaluation.analysis.advice import advice
from rag_titan.evaluation.analysis.slices import MIN_SLICE, known, slice_keys

FLAG_Z = 2.6
MIN_FAILURES = 5
# a cell is explained by a more concentrated one holding this share of its failures
EXPLAINED_SHARE = 0.8


def weakness_map(records, metadata, keys=None, flag_z=FLAG_Z):
    """
    Return the flagged cells, largest excess first.

    Args:
        records: the output of attribute_failures().
        metadata: the output of question_metadata().
        keys: the slice keys; default every key the questions have.
        flag_z: the z score a cell must exceed.
    """
    rows = known(records)
    totals = _count(rows)
    found = []
    for key in slice_keys(metadata, keys):
        for value, members in _groups(rows, metadata, key).items():
            found += _cells(len(rows), totals, members, (key, value), flag_z)
    cells = [cell for cell, _ in _fold_explained(found)]
    return sorted(cells, key=lambda cell: -cell["excess"])


def z_score(count1, n1, count2, n2):
    """Return the two-proportion z score, or None when it cannot be told (no spread)."""
    pooled = (count1 + count2) / (n1 + n2)
    if not 0 < pooled < 1:
        return None
    spread = sqrt(pooled * (1 - pooled) * (1 / n1 + 1 / n2))
    return (count1 / n1 - count2 / n2) / spread


def _groups(rows, metadata, key):
    """Return {value: [records]} of one slice key."""
    groups = {}
    for record in rows:
        value = metadata.get(record["id"], {}).get(key)
        if value is not None:
            groups.setdefault(value, []).append(record)
    return groups if len(groups) > 1 else {}


def _cells(total, totals, members, name, flag_z):
    """Return the flagged cells of one slice (name = (key, value)), one per failure code."""
    key, value = name
    n1, n2 = len(members), total - len(members)
    if n1 < MIN_SLICE or n2 < MIN_SLICE:
        return []
    inside = _count(members)
    cells = []
    for code, count in inside.items():
        outside = totals[code] - count
        z = z_score(count, n1, outside, n2)
        if count >= MIN_FAILURES and z is not None and z > flag_z:
            ids = {record["id"] for record in members if record["code"] == code}
            cells.append(({"slice": f"{key}={value}", "key": key, "value": str(value),
                           "code": code, "count": count, "n": n1, "z": z,
                           "excess": n1 * (count / n1 - outside / n2),
                           "try": advice(code, key, value), "also_explains": []}, ids))
    return cells


def _fold_explained(found):
    """
    Drop each cell whose failures are mostly those of a more concentrated cell of the same code.

    Args:
        found: [(cell, set of the ids of its failed questions)].
    """
    kept = []
    for cell, ids in sorted(found, key=lambda pair: -pair[0]["count"] / pair[0]["n"]):
        owner = _explainer(cell, ids, kept)
        if owner is None:
            kept.append((cell, ids))
        else:
            owner["also_explains"].append(cell["slice"])
    return kept


def _explainer(cell, ids, kept):
    """
    Return the kept cell that holds most of this cell's failures, or None.

    A question has one failure code, so cells of different codes never share a failed question:
    the overlap test also means "same code".
    """
    for other, other_ids in kept:
        more_concentrated = other["count"] / other["n"] > cell["count"] / cell["n"]
        if more_concentrated and len(ids & other_ids) >= EXPLAINED_SHARE * len(ids):
            return other
    return None


def _count(records):
    """Return {failure code: how many of the records have it}."""
    counts = {}
    for record in records:
        if record["code"]:
            counts[record["code"]] = counts.get(record["code"], 0) + 1
    return counts
