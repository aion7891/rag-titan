"""
Which golden questions are checked enough to score with: the require_validated levels.

| require_validated | A question is used when |
|---|---|
| True | a person validated it ("validated": true) |
| "batch" | ... or an audit accepted its batch: {"method": "batch", "error_upper" <= 0.10} |
| "auto" | ... or the generator accepted it: {"method": "auto", "confidence" >= 0.9} |
| False | always (the report says how many a person checked) |

The {...} is the question's "validation" block.

From strict to loose: a person checked this question; a person checked a random sample of
its batch and found few errors; only the models checked it.
"""

AUTO_MIN = 0.90          # the generator's accept line (verify/confidence.py ACCEPT_AT)
MAX_BATCH_ERROR = 0.10   # an audit accepts a batch whose error rate is at most 10% (95% bound)
LEVELS = (True, "batch", "auto", False)


def check_level(require_validated):
    """Raise a ValueError unless require_validated is True, False, "batch" or "auto"."""
    # 1 and 0 are refused on purpose: only True and False say yes or no
    if not isinstance(require_validated, bool) and require_validated not in ("batch", "auto"):
        raise ValueError("require_validated must be True, False, \"batch\" or \"auto\", "
                         f"got {require_validated!r}")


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
    return require_validated == "auto" and validation.get("method") == "auto" \
        and _number(validation.get("confidence")) >= AUTO_MIN


def why_untrusted(record):
    """A few words on what the record's checking lacks, for the error message."""
    validation = record.get("validation") if isinstance(record.get("validation"), dict) else {}
    method = validation.get("method")
    if method == "auto":
        return f"auto confidence {_number(validation.get('confidence')):.2f}"
    if method == "batch":
        return f"batch error up to {_number(validation.get('error_upper'), 1):.0%}"
    return "not checked"


def _batch_accepted(validation):
    """True for an audited batch whose error rate is low enough."""
    return validation.get("method") == "batch" \
        and _number(validation.get("error_upper"), 1) <= MAX_BATCH_ERROR


def _number(value, missing=0.0):
    """The value when it is a number (not a bool), else missing."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return value
    return missing
