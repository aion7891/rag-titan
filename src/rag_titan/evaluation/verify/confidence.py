"""
Confidence: the product of one factor per check, and the decision it leads to.

| Factor | Value |
| round trip | 1 when the verifier's answer agrees (every required fact, F1 0.5 or more) |
| closed book | 1 if the verifier could not answer without the documents, 0.3 if it could |
| alternatives | 1 if no other passage answers, 0.95 if some answer the same, 0.4 if one conflicts |
| type check | 1 if check 5 passed, 0.6 if not (verify/by_type.py), or if it reclassified |
| models | 1 if generator and verifier differ, 0.9 if they are the same model |

0.90 and above: accepted. 0.60 to 0.90: review. Below 0.60: dropped; but a conflict always
goes to review, never dropped or accepted: the documents contradict each other, and only a person
can say which one is right. The factors and lines are starting points, to be calibrated against
human-checked labels (benchmark B2).

The design scaled the round-trip factor with F1 (0.7 at F1 0.5 up to 1.0 at F1 1.0). On real
documents that sent right answers to review only because the verifier worded them differently:
the required facts say whether an answer is right, F1 mostly says how it is phrased. In B1, 61
of 62 such questions were right. So an agreeing answer now counts fully, and F1 0.5 stays the
floor below which the answer disagrees and the question is dropped.
"""

ACCEPT_AT = 0.90
REVIEW_AT = 0.60
SAME_MODEL = 0.9
ALTERNATIVE_AGREES = 0.95
CONFLICT = 0.4


def round_trip_factor(f1):
    """The round-trip factor of an agreeing answer: 1, whatever its token F1 (0 to 1)."""
    if not 0 <= f1 <= 1:
        raise ValueError(f"f1 must be between 0 and 1, got {f1!r}")
    return 1.0


def alternatives_factor(found):
    """The factor of check 4, from find_alternatives()."""
    if found["conflicts"]:
        return CONFLICT
    return ALTERNATIVE_AGREES if found["alternative_evidence"] else 1.0


def confidence(factors):
    """The product of the factors."""
    value = 1.0
    for factor in factors.values():
        value *= factor
    return value


def decide(value, accept_at=ACCEPT_AT, review_at=REVIEW_AT):
    """Return "accept", "review" or "drop" for a confidence."""
    if not 0 <= review_at <= accept_at <= 1:
        raise ValueError("thresholds must satisfy 0 <= review_at <= accept_at <= 1")
    if value >= accept_at:
        return "accept"
    return "review" if value >= review_at else "drop"
