"""
Slices: the same score, cut by what kind of question it was.

    slices = build_slices(records, metadata)
    slices["task_type"]["multi_hop"]    # {"n": 60, "failed": 48, "pass_rate": 0.2, ...}

An overall score hides that one kind of question fails. A slice groups the questions that
share a value of a golden metadata key (task_type, difficulty, topic, style, hops) and gives
that group its own pass rate with an error range. A slice of fewer than 30 questions has an
error range of about +-18 points: it is shown but marked "ranked": False, and never flagged.
"""

from rag_titan.evaluation.analysis.intervals import wilson_interval
from rag_titan.evaluation.golden import load_golden

# the golden metadata keys that make slices
SLICE_KEYS = ("task_type", "difficulty", "topic", "style", "hops", "evidence_size")
MIN_SLICE = 30


def question_metadata(golden, queries):
    """
    Return {question id: {key: value}} for the slice keys, from the golden questions.

    A key a golden record lacks is taken from the query record, so data collected with
    the metadata still attached works without a separate golden file. "answerable" is
    always a key: questions the documents cannot answer are a slice of their own.
    """
    records = {record["id"]: record for record in load_golden(golden)} if golden else {}
    found = {}
    for query in queries:
        source = {**query, **records.get(query["id"], {})}
        found[query["id"]] = {key: source[key] for key in SLICE_KEYS
                              if source.get(key) is not None}
        found[query["id"]]["answerable"] = source.get("answerable") is not False
    return found


def slice_keys(metadata, keys=None):
    """Return the keys to slice by: the ones asked for, or every key some question has."""
    if keys is not None:
        return list(keys)
    present = {key for item in metadata.values() for key in item}
    return [key for key in (*SLICE_KEYS, "answerable") if key in present]


def known(records):
    """Return the records whose result is known: failed, or answered correctly."""
    return [record for record in records if record["code"] or record["outcome"] is True]


def build_slices(records, metadata, keys=None, confidence=0.95):
    """
    Return {key: {value: stats}} where stats has "n" (questions with a known result),
    "failed", "pass_rate", "interval" (Wilson) and "ranked" (True from 30 questions).

    Args:
        records: the output of attribute_failures().
        metadata: the output of question_metadata().
        keys: the metadata keys to slice by; default every key the questions have.
    """
    result = {}
    for key in slice_keys(metadata, keys):
        groups = {}
        for record in known(records):
            value = metadata.get(record["id"], {}).get(key)
            if value is not None:
                groups.setdefault(value, []).append(record)
        if len(groups) > 1:
            result[key] = {str(value): _stats(group, confidence)
                           for value, group in sorted(groups.items(), key=lambda p: str(p[0]))}
    return result


def _stats(group, confidence):
    """Return the numbers of one slice."""
    failed = sum(bool(record["code"]) for record in group)
    passed = len(group) - failed
    return {"n": len(group), "failed": failed, "pass_rate": passed / len(group),
            "interval": wilson_interval(passed, len(group), confidence),
            "ranked": len(group) >= MIN_SLICE}
