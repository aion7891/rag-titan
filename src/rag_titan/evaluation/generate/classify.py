"""
Confirm a question's type from the record itself: models do not always write what was asked.

| Observed in the record | Type |
| answerable is false | unanswerable |
| the answer gives steps ("first", "then", "after that", numbered) | procedural |
| the answer states a condition ("if", "unless", "except", "provided") | conditional |
| a required fact holds a number (an amount, a duration, a count) | numeric |
| otherwise | fact |

Steps and conditions come before numbers: "hold the button for 15 seconds, then unplug it"
is a procedure that happens to hold a number. A number is a number on its own: the 6 of a
product code such as "V6" is not an amount (the B1 benchmark found both).

Records with evidence in several spans keep the type they were written for: comparison,
multi-hop and summary questions are tested by check 5 (verify/by_type.py).
"""

import re

# "first" and "next" are steps only at the start of a sentence or before a comma: "the first
# day" and "the next year" are not steps.
STEPS = re.compile(r"(^|[.;:!?]\s+)(first|next)\b|\b(first|next),|"
                   r"\b(then|after that|afterwards|finally|step \d)\b|(^|\s)\d\.\s", re.I)
CONDITION = re.compile(r"\b(if|unless|except|only when|provided that|as long as)\b", re.I)
NUMBER = re.compile(r"(?<![A-Za-z\d])\d+(?:[.,]\d+)?(?![A-Za-z])")


def confirm_type(record):
    """Return the question type the record really has."""
    if record.get("answerable") is False:
        return "unanswerable"
    if len(record.get("expected_evidence") or []) > 1:
        return record.get("task_type") or "fact"
    answer = record.get("expected_answer") or ""
    if STEPS.search(answer):
        return "procedural"
    if CONDITION.search(answer):
        return "conditional"
    if any(NUMBER.search(fact) for fact in record.get("required_facts") or []):
        return "numeric"
    return "fact"


def numbers_in_evidence(record):
    """Check 5 for numeric questions: every number of the answer is also in the quotes."""
    numbers = set(re.findall(r"\d+(?:[.,]\d+)?", record.get("expected_answer") or ""))
    quotes = " ".join(item["quote"] for item in record.get("expected_evidence") or [])
    return numbers <= set(re.findall(r"\d+(?:[.,]\d+)?", quotes))
