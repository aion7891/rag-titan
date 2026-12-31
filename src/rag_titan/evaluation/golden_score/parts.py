"""
Four parts of the golden set score, by code: C capabilities, S scenarios, V trusted, E evidence.

    part = capabilities(records)
    part     # {"score": 0.875, "detail": "7 of 8 question types", "missing": ["summary"]}

Every part gives a score from 0 to 1 (or None when it cannot be told), a detail line for the
report and what is missing, so the report can say what to add. The fifth part, R risks, is
in risks.py because it reads the brief.
"""

from rag_titan.evaluation.golden import check_golden
from rag_titan.evaluation.trust import is_trusted

# the question types the generator writes (generate/plan.py TYPE_MIX)
QUESTION_TYPES = ("fact", "procedural", "numeric", "comparison", "multi_hop", "summary",
                  "conditional", "unanswerable")
MIN_PER_TYPE = 2       # a type with fewer questions is not really tested
MIN_SCENARIO = 5       # a slice with fewer questions has no score that means anything
RANKED_SLICE = 30      # the size a report ranks a slice at (analysis/slices.py MIN_SLICE)
SCENARIO_KEYS = ("task_type", "difficulty", "topic")


def question_type(record):
    """
    The record's question type: its task_type, "unanswerable" when it is marked so, or None.

    Args:
        record: a golden question.
    """
    if isinstance(record.get("task_type"), str) and record["task_type"]:
        return record["task_type"]
    return "unanswerable" if record.get("answerable") is False else None


def capabilities(records):
    """
    C: the share of the question types that have at least MIN_PER_TYPE questions.

    Args:
        records: the golden questions.
    """
    counts = _count(question_type(record) for record in records)
    tested = [name for name in QUESTION_TYPES if counts.get(name, 0) >= MIN_PER_TYPE]
    missing = [name for name in QUESTION_TYPES if name not in tested]
    detail = f"{len(tested)} of {len(QUESTION_TYPES)} question types"
    unlabelled = counts.get(None, 0)
    if unlabelled:
        detail += f" ({unlabelled} questions have no task_type)"
    return {"score": len(tested) / len(QUESTION_TYPES), "detail": detail, "missing": missing}


def scenarios(records):
    """
    S: the share of the slices a report shows that hold at least MIN_SCENARIO questions.

    A slice is one value of task_type, difficulty or topic ("multi_hop", "hard", "travel").

    Args:
        records: the golden questions.
    """
    slices = {}
    for record in records:
        values = {"task_type": question_type(record), "difficulty": record.get("difficulty"),
                  "topic": record.get("topic")}
        for key in SCENARIO_KEYS:
            if isinstance(values[key], str) and values[key]:
                slices[(key, values[key])] = slices.get((key, values[key]), 0) + 1
    if not slices:
        return {"score": None, "detail": "no task_type, difficulty or topic to slice by",
                "missing": []}
    small = sorted(f"{key}={value} ({count})" for (key, value), count in slices.items()
                   if count < MIN_SCENARIO)
    full = len(slices) - len(small)
    ranked = sum(count >= RANKED_SLICE for count in slices.values())
    detail = (f"{full} of {len(slices)} slices have {MIN_SCENARIO} or more questions "
              f"({ranked} have {RANKED_SLICE}, the size a report ranks)")
    return {"score": full / len(slices), "detail": detail, "missing": small}


def trusted(records):
    """
    V: the share of records trusted at "judged": the judge passed them or a person checked.

    Args:
        records: the golden questions.
    """
    untrusted = [record["id"] for record in records if not is_trusted(record, "judged")]
    kept = len(records) - len(untrusted)
    detail = f"{kept}/{len(records)} judged pass or checked by a person"
    return {"score": kept / len(records), "detail": detail, "missing": untrusted}


def evidence(records, documents=None):
    """
    E: the share of records without a check_golden problem (evidence, answer, facts).

    Args:
        records: the golden questions.
        documents: {doc_id: text}; when given, every quote must still be in them.
    """
    problems = {}
    for item in check_golden(records, documents)["problems"]:
        problems.setdefault(item["id"], item["problem"])
    clean = len(records) - len(problems)
    detail = f"{clean}/{len(records)} with evidence, answer and facts in order"
    if documents is None:
        detail += " (documents not given: quotes not checked)"
    missing = [f"{record_id}: {problem}" for record_id, problem in problems.items()]
    return {"score": clean / len(records), "detail": detail, "missing": missing}


def _count(values):
    """{value: how often}."""
    counts = {}
    for value in values:
        counts[value] = counts.get(value, 0) + 1
    return counts
