"""
Scores from labels, by code only: a judge labels, it never scores.

    scores = check_scores(record, code, labels)     # {check: 0..1, or None, or "n/a"}
    outcome_of(scores["faithfulness"])              # "pass" (1), "fail" (< 1) or None

| Check | Score |
| correctness | 0 when a claim is contradicted or the answer does not answer the question;
|             | 0.5 when it answers it partly; else 1 |
| faithfulness | supported claims / claims (claims code copied count as supported) |
| completeness | required facts / (required facts + missing key facts) |
| evidence_fit | yes 1, partly 0.5, no 0; never above the share of required facts in it |
| single_answer, clear_question, fits_brief | 1 or 0 |
| answerable | 1 when the judge agrees with the record's label, else 0 |

A check code decided keeps code's outcome (pass 1, fail 0). None means the labels a score
needs are missing (dropped or not given): the panel then asks for a second look.
"""

from rag_titan.evaluation.judge.claims import split_claims

PARTS = {"yes": 1.0, "partly": 0.5, "no": 0.0}
ONE_LABEL = {"single_answer": ("single_answer", "yes"), "clear_question": ("clear", "yes"),
             "fits_brief": ("brief", "fits")}


def check_scores(record, code, labels):
    """
    Return {check: score} for one judge: a number from 0 to 1, None, or "n/a".

    Args:
        record: the golden record.
        code: its code_checks() result.
        labels: the judge's checked labels (labels.ask_labels()["labels"]).
    """
    scores = {}
    for name, check in code["checks"].items():
        if check["outcome"] in ("pass", "fail", "n/a"):
            scores[name] = {"pass": 1.0, "fail": 0.0, "n/a": "n/a"}[check["outcome"]]
        else:
            scores[name] = _judged(name, record, code, labels)
    return scores


def outcome_of(score):
    """
    "pass" for 1, "fail" for less, None for no score ("n/a" stays "n/a").

    Args:
        score: a check_scores() value.
    """
    if score is None or score == "n/a":
        return score
    return "pass" if score >= 1.0 else "fail"


def record_score(scores):
    """
    The mean of the scores that are numbers (for sorting and the summary; the status decides).

    Args:
        scores: {check: score}.
    """
    numbers = [value for value in scores.values() if isinstance(value, float)]
    return round(sum(numbers) / len(numbers), 3) if numbers else None


def claim_labels(code, labels):
    """
    {claim number: label} with code's labels first: a copied claim is supported, a claim with a
    wrong number is contradicted, whatever a judge said.

    Args:
        code: the code_checks() result.
        labels: one judge's labels.
    """
    judged = {n: item["label"] for n, item in (labels.get("claims") or {}).items()}
    found = {}
    for n, claim in enumerate(code["claims"], start=1):
        sure = {"copied": "supported", "wrong_number": "contradicted"}.get(claim["code"])
        if sure or n in judged:
            found[n] = sure or judged[n]
    for n, label in judged.items():
        found.setdefault(n, label)
    return found


def _judged(name, record, code, labels):
    """The score of one open check from a judge's labels, or None."""
    if name == "correctness":
        return _correctness(record, code, labels)
    if name == "faithfulness":
        return _faithfulness(record, code, labels)
    if name == "completeness":
        missing = labels.get("missing_key_facts")
        facts = len(record.get("required_facts") or [])
        return None if missing is None or not facts else round(facts / (facts + len(missing)), 3)
    if name == "evidence_fit":
        return _evidence_fit(record, labels)
    if name == "answerable":
        said = (labels.get("answerable") or {}).get("label")
        if said is None:
            return None
        return 1.0 if (said == "yes") == (record.get("answerable", True) is not False) else 0.0
    key, good = ONE_LABEL[name]
    said = (labels.get(key) or {}).get("label")
    return None if said is None else float(said == good)


def _correctness(record, code, labels):
    answers = (labels.get("answers_question") or {}).get("label")
    claims = claim_labels(code, labels)
    if "contradicted" in claims.values():
        return 0.0
    if answers is None or len(claims) < _claim_count(record):
        return None
    return PARTS[answers]


def _faithfulness(record, code, labels):
    claims = claim_labels(code, labels)
    count = _claim_count(record)
    if not count or len(claims) < count:
        return None
    return round(sum(label == "supported" for label in claims.values()) / count, 3)


def _evidence_fit(record, labels):
    proves = (labels.get("evidence_proves") or {}).get("label")
    if proves is None:
        return None
    score = PARTS[proves]
    facts = labels.get("facts") or {}
    wanted = len(record.get("required_facts") or [])
    if facts and wanted:              # the quote must hold the required facts too
        held = sum(item["label"] != "missing" for item in facts.values())
        score = min(score, held / wanted)
    return round(score, 3)


def _claim_count(record):
    """How many claims the answer has: the split the judge was shown (view.py)."""
    return len(split_claims(record.get("expected_answer")))
