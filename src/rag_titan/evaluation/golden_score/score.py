"""
The golden set score: one number from five parts, every part and weight shown.

    report = golden_score("golden.json", documents=texts, brief=load_brief("golden-brief.md"))
    report["score"]       # 71: the weighted mean of the parts that apply, times 100
    report["parts"]["V"]  # {"name": "trusted", "score": 0.92, "weight": 1.0, "detail": ...}

| Part | Question it answers |
|---|---|
| C capabilities | are the question types tested? |
| S scenarios | do the report's slices have enough questions to mean something? |
| V trusted | did the judge or a person check the questions? |
| E evidence | are the answer keys complete, and the quotes still in the documents? |
| R risks | does a question cover each risk of the brief? |

A part that cannot be told (R without a brief) is n/a: it is left out of the mean and named.
"""

import re

from rag_titan.evaluation.golden import load_golden
from rag_titan.evaluation.golden_score.parts import capabilities, evidence, scenarios, trusted
from rag_titan.evaluation.golden_score.readiness import stage_readiness
from rag_titan.evaluation.golden_score.risks import risks
from rag_titan.evaluation.golden_score.set_warnings import set_warnings

PARTS = {"C": "capabilities", "S": "scenarios", "V": "trusted", "E": "evidence", "R": "risks"}
WEIGHT = re.compile(r"^\s*([A-Za-z])\s*=\s*([0-9]*\.?[0-9]+)\s*$")


def parse_weights(weights):
    """
    Return {part letter: weight} for every part: the default 1, changed by the given ones.

    Args:
        weights: None, a dict like {"V": 2}, or a text like "V=2,R=2".
    """
    found = {letter: 1.0 for letter in PARTS}
    if weights is None:
        return found
    if isinstance(weights, str):
        pairs = {}
        for piece in filter(str.strip, weights.split(",")):
            match = WEIGHT.match(piece)
            if not match:
                raise ValueError(f"weight {piece.strip()!r} must look like V=2")
            pairs[match.group(1)] = float(match.group(2))
        weights = pairs
    if not isinstance(weights, dict):
        raise ValueError(f"weights must be a dict or a text like V=2,R=2, got {weights!r}")
    for letter, weight in weights.items():
        key = str(letter).upper()
        if key not in PARTS:
            raise ValueError(f"unknown part {letter!r}: use C, S, V, E or R")
        if isinstance(weight, bool) or not isinstance(weight, (int, float)) or weight < 0:
            raise ValueError(f"the weight of {key} must be a number of 0 or more, got {weight!r}")
        found[key] = float(weight)
    return found


def golden_score(questions, documents=None, brief=None, weights=None):
    """
    Score a golden set by code: the parts, the score, stage readiness and warnings.

    Args:
        questions: a golden JSON file path, or a list of records.
        documents: {doc_id: text}; when given, the evidence quotes are checked against them.
        brief: a loaded brief (load_brief()) or None; R needs its Risks.
        weights: the part weights (parse_weights()); None means all equal.

    Returns:
        {"score": 0-100 or None, "parts": {letter: part}, "readiness": [rows],
         "warnings": [lines], "advice": [lines], "questions": count}
    """
    records = load_golden(questions)
    weights = parse_weights(weights)
    found = {"C": capabilities(records), "S": scenarios(records), "V": trusted(records),
             "E": evidence(records, documents), "R": risks(records, brief)}
    parts = {letter: {"name": PARTS[letter], "weight": weights[letter], **found[letter]}
             for letter in PARTS}
    return {"score": combine(parts), "parts": parts,
            "readiness": stage_readiness(records, documents),
            "warnings": set_warnings(records), "advice": advice(parts),
            "questions": len(records)}


def combine(parts):
    """
    The weighted mean of the parts that apply, times 100 and rounded; None if none applies.

    Args:
        parts: {letter: {"score": 0-1 or None, "weight": number}}.
    """
    used = [(part["score"], part["weight"]) for part in parts.values()
            if part["score"] is not None]
    total = sum(weight for _, weight in used)
    if not total:
        return None
    return round(100 * sum(score * weight for score, weight in used) / total)


def advice(parts):
    """
    The lines that say what would raise the score most, the weakest weighted part first.

    Args:
        parts: the scored parts.
    """
    hints = {"C": "add questions of type {}", "S": "add questions to the small slices {}",
             "V": "judge or check {} more questions (rag-titan golden judge)",
             "E": "fix the answer keys of {}", "R": "add questions for the risks {}"}
    lines = []
    open_parts = [(part["weight"] * (1 - part["score"]), letter) for letter, part in
                  parts.items() if part["score"] is not None and part["missing"]]
    for _, letter in sorted(open_parts, key=lambda item: -item[0]):
        missing = parts[letter]["missing"]
        if letter == "V":
            lines.append(hints["V"].format(len(missing)))
            continue
        items = [f'"{item}"' if letter == "R" else str(item) for item in missing[:3]]
        shown = ", ".join(items) + (" ..." if len(missing) > 3 else "")
        lines.append(hints[letter].format(shown))
    return lines
