"""
Which golden questions are checked enough to score with: the require_validated levels.

| require_validated | A question is used when |
|---|---|
| True | a person validated it ("validated": true) |
| "batch" | ... or an audit accepted its batch: {"method": "batch", "error_upper" <= 0.10} |
| "judged" | ... or the golden judge passed it: {"judge": {"status": "pass", ...}} |
| "auto" | ... or the generator accepted it: {"method": "auto", "confidence" >= 0.9} |
| False | always (the report says how many a person checked) |

The {...} is the question's "validation" block.

From strict to loose: a person checked this question; a person checked a random sample of
its batch and found few errors; the golden judge's panel passed it; only the models checked it.
A judge pass counts only while the record is the one that was judged: change its question,
answer, facts or evidence and it waits for the judge again (record_fingerprint).
trust_notice() says in one line how a set was checked and how many questions are scored.
"""

import hashlib
import json

AUTO_MIN = 0.90          # the generator's accept line (verify/confidence.py ACCEPT_AT)
MAX_BATCH_ERROR = 0.10   # an audit accepts a batch whose error rate is at most 10% (95% bound)
LEVELS = (True, "batch", "judged", "auto", False)
# what a judge's verdict is about: a change to any of these makes the verdict old
JUDGED_KEYS = ("question", "answerable", "expected_answer", "required_facts",
               "expected_evidence", "alternative_evidence", "conflicting_evidence")


def check_level(require_validated):
    """Raise a ValueError unless require_validated is True, False, "batch", "judged" or "auto"."""
    # 1 and 0 are refused on purpose: only True and False say yes or no
    if not isinstance(require_validated, bool) and \
            require_validated not in ("batch", "judged", "auto"):
        raise ValueError("require_validated must be True, False, \"batch\", \"judged\" or "
                         f"\"auto\", got {require_validated!r}")


def is_trusted(record, require_validated):
    """
    Return True when the record is checked enough for the level.

    Args:
        record: a golden question.
        require_validated: one of LEVELS.
    """
    if require_validated is False or record.get("validated") is True:
        return True
    if require_validated is True:
        return False
    validation = record.get("validation") if isinstance(record.get("validation"), dict) else {}
    if _batch_accepted(validation):
        return True
    if require_validated in ("judged", "auto") and judge_passed(record):
        return True
    return require_validated == "auto" and validation.get("method") == "auto" \
        and _number(validation.get("confidence")) >= AUTO_MIN


def why_untrusted(record):
    """A few words on what the record's checking lacks, for the error message."""
    validation = record.get("validation") if isinstance(record.get("validation"), dict) else {}
    judge = validation.get("judge") if isinstance(validation.get("judge"), dict) else None
    if judge and judge.get("record") != record_fingerprint(record):
        return "changed since judged"
    if judge and judge.get("status") != "pass":
        return f"judge said {judge.get('status')}"
    method = validation.get("method")
    if method == "auto":
        return f"auto confidence {_number(validation.get('confidence')):.2f}"
    if method == "batch":
        return f"batch error up to {_number(validation.get('error_upper'), 1):.0%}"
    return "not checked"


def judge_passed(record):
    """True when the golden judge passed this very record (not an older version of it)."""
    validation = record.get("validation") if isinstance(record.get("validation"), dict) else {}
    judge = validation.get("judge")
    return isinstance(judge, dict) and judge.get("status") == "pass" \
        and judge.get("record") == record_fingerprint(record)


def record_fingerprint(record):
    """
    A short hash of what a judge checks in the record (JUDGED_KEYS).

    Args:
        record: a golden question.
    """
    judged = {key: record.get(key) for key in JUDGED_KEYS}
    text = json.dumps(judged, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def _batch_accepted(validation):
    """True for an audited batch whose error rate is low enough."""
    return validation.get("method") == "batch" \
        and _number(validation.get("error_upper"), 1) <= MAX_BATCH_ERROR


def _number(value, missing=0.0):
    """The value when it is a number (not a bool), else missing."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return value
    return missing


def trust_notice(records, used, level, path):
    """
    "50 questions: 0 checked by a person, 41 passed the judge, 6 to fix, 3 unsure; scored on
    41 (level judged)." and where to review the rest.

    Args:
        records: every golden record.
        used: the records scored.
        level: the name of the level used (yes, batch, judged or auto).
        path: the golden file.
    """
    person = sum(record.get("validated") is True for record in records)
    verdicts = [_status(record) for record in records]
    parts = [f"{person} checked by a person"]
    if verdicts.count(None) < len(verdicts):
        parts += [f"{verdicts.count('pass')} passed the judge", f"{verdicts.count('fix')} to fix",
                  f"{verdicts.count('unsure')} unsure"]
    accepted = sum(_accepted(record) for record in records)
    parts.append(f"{accepted} accepted by the generator")
    if verdicts.count(None):
        parts.append(f"{verdicts.count(None)} not judged")
    lines = [f"{len(records)} questions: {', '.join(parts)}; scored on {len(used)} "
             f"(level {level})."]
    if len(used) < len(records):
        lines.append(f"Review the others: rag-titan golden review {path}")
    return "\n".join(lines)


def _accepted(record):
    """True when the generator accepted the record (method auto, confidence high enough)."""
    validation = record.get("validation") if isinstance(record.get("validation"), dict) else {}
    confidence = validation.get("confidence")
    return validation.get("method") == "auto" and isinstance(confidence, (int, float)) \
        and not isinstance(confidence, bool) and confidence >= AUTO_MIN


def _status(record):
    """The judge's status of this very record, or None (not judged, or changed since)."""
    validation = record.get("validation") if isinstance(record.get("validation"), dict) else {}
    judge = validation.get("judge") if isinstance(validation.get("judge"), dict) else {}
    if judge_passed(record):
        return "pass"
    if judge.get("record") == record_fingerprint(record):
        return judge.get("status")
    return None
