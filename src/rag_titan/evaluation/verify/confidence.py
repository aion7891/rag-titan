"""
Confidence: the product of one factor per check, and the decision it leads to.

| Factor | Value |
| round trip | 0.7 + 0.6 (F1 - 0.5): F1 0.5 gives 0.7, 1.0 gives 1.0 |
| closed book | 1 if the verifier could not answer without the documents, 0.3 if it could |
| type check | 1 if passed, 0.6 if not (numeric: the number must be in the quote) |
| models | 1 if generator and verifier differ, 0.9 if they are the same model |

0.90 and above: accepted. 0.60 to 0.90: review. Below 0.60: dropped. The factors and lines are
the design's starting points; they are to be calibrated against human-checked labels (0.16.3).
"""

ACCEPT_AT = 0.90
REVIEW_AT = 0.60
SAME_MODEL = 0.9


def round_trip_factor(f1):
    """The round-trip factor of an agreeing answer with this token F1 (0.5 to 1)."""
    return 0.7 + 0.6 * (f1 - 0.5)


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
