"""
Optional metadata on golden questions: the keys that let a report be sliced and weighted.

    {"id": "g1", "question": "...", "task_type": "multi_hop", "difficulty": "hard",
     "topic": "travel", "style": "paraphrase", "weight": 2.0, "smoke": true}

Every key is optional and unknown keys are ignored, so old golden files load
unchanged. When a key is present it must have the right shape: a wrong value
here would put a question in the wrong slice without any error.
"""

DIFFICULTIES = ("easy", "medium", "hard")
EVIDENCE_SIZES = ("short", "long", "crossing")      # golden_sizes.py works them out

# key -> what it means, for the docs and for error messages
KNOWN_METADATA = {
    "task_type": "kind of question, free text (fact, numeric, multi_hop, unanswerable, ...)",
    "difficulty": "easy, medium or hard",
    "difficulty_score": "number from 0 to 1",
    "topic": "name of the subject the question is about",
    "hops": "how many passages the answer needs (whole number, at least 1)",
    "evidence_order": "multi-hop: the positions of the evidence spans in the order they must be "
                      "found, e.g. [0, 1]",
    "style": "how the question is worded (natural, paraphrase, keyword, noisy)",
    "weight": "how much the question counts in weighted scores (number above 0)",
    "smoke": "True for the small fast subset",
    "evidence_size": "short, long or crossing: how the gold evidence is spread in its document "
                     "(rag-titan golden sizes)",
    "critical": "True for a question a release must never get wrong (evaluate "
                "--fail-on-critical)",
    "validation": "dict describing how the labels were checked, e.g. {'method': 'auto'}",
}


def check_metadata(record):
    """
    Raise a ValueError naming the question when a metadata key has a wrong value.

    Args:
        record: one golden question dict.
    """
    for key in KNOWN_METADATA:
        if key in record and record[key] is not None:
            problem = _problem(key, record[key])
            if problem is None and key == "evidence_order":
                problem = _order_problem(record[key], record.get("expected_evidence"))
            if problem:
                raise ValueError(f"Question {record.get('id')!r}: '{key}' {problem}, "
                                 f"got {record[key]!r}")


def _problem(key, value):
    """Return what is wrong with one metadata value, or None when it is fine."""
    if key in ("task_type", "topic", "style"):
        return None if isinstance(value, str) and value.strip() else "must be a non-empty text"
    if key == "difficulty":
        return None if value in DIFFICULTIES else f"must be one of {', '.join(DIFFICULTIES)}"
    if key == "evidence_size":
        return None if value in EVIDENCE_SIZES else f"must be one of {', '.join(EVIDENCE_SIZES)}"
    if key == "difficulty_score":
        return None if _is_number(value) and 0 <= value <= 1 else "must be a number from 0 to 1"
    if key == "weight":
        return None if _is_number(value) and value > 0 else "must be a number above 0"
    if key == "hops":
        ok = isinstance(value, int) and not isinstance(value, bool) and value >= 1
        return None if ok else "must be a whole number of at least 1"
    if key == "evidence_order":
        whole = isinstance(value, list) and all(
            isinstance(n, int) and not isinstance(n, bool) and n >= 0 for n in value)
        return None if whole and value else "must be a list of span positions (0, 1, ...)"
    if key in ("smoke", "critical"):
        return None if isinstance(value, bool) else "must be true or false"
    return None if isinstance(value, dict) else "must be a dict"


def _order_problem(order, evidence):
    """An evidence order must name every evidence span once."""
    if isinstance(evidence, list) and sorted(order) != list(range(len(evidence))):
        return f"must list each of the {len(evidence)} evidence spans once"
    return None


def _is_number(value):
    """Return True for a real number (not a bool, not NaN)."""
    return isinstance(value, (int, float)) and not isinstance(value, bool) and value == value
