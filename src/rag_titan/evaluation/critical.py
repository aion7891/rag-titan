"""
Critical questions: the golden questions a release must never get wrong.

    {"id": "g-0003", "question": "How many days do refunds take?", ..., "critical": true}

    marked = mark_critical("golden.json", ids=["g-0003"])       # or from_risks=brief
    gate = critical_results(golden, report["analysis"]["outcomes"])
    gate["failed"]        # [{"id": "g-0003", "code": "WRONG_ANSWER", ...}]: block the release

A critical question passes only when the evaluation knows it passed: a failed one and one
whose result cannot be told ("unknown") both fail the gate, and so does one that was not
asked. `rag-titan evaluate --fail-on-critical` exits with 1 then. Marking a question does
not change what the golden judge checked, so its verdict stays.
"""

import json
from pathlib import Path

from rag_titan.evaluation.golden import load_golden
from rag_titan.evaluation.golden_score.risks import covering_ids, risk_items
from rag_titan.evaluation.trust import is_trusted, why_untrusted


def critical_ids(records):
    """
    The ids of the critical questions, in file order.

    Args:
        records: the golden questions.
    """
    return [record["id"] for record in records if record.get("critical") is True]


def mark_critical(path, ids=None, from_risks=None, unmark=False):
    """
    Mark (or unmark) questions as critical in a golden file and save it.

    Args:
        path: the golden JSON file.
        ids: the question ids to mark; with unmark and no ids, every question is unmarked.
        from_risks: a loaded brief: mark the questions that cover one of its Risks.
        unmark: True to take the mark away instead.

    Returns:
        {"changed": [ids], "critical": [ids after the change], "risks": {risk: [ids]}}
    """
    records = load_golden(str(path))
    known = {record["id"] for record in records}
    wanted, risks = list(ids or []), {}
    unknown = [item for item in wanted if item not in known]
    if unknown:
        raise ValueError(f"no golden question with the id {', '.join(map(str, unknown))}")
    if from_risks is not None:
        items = risk_items(from_risks)
        if not items:
            raise ValueError("the brief has no Risks to mark questions from: write them "
                             "under ## Risks")
        risks = {item: covering_ids(records, item) for item in items}
        wanted += [record_id for found in risks.values() for record_id in found]
    if not wanted and not unmark:
        raise ValueError("give the ids to mark, or a brief with Risks")
    targets = set(wanted) if wanted else known
    changed = []
    for record in records:
        if record["id"] in targets and (record.get("critical") is True) == unmark:
            if unmark:
                record.pop("critical", None)
            else:
                record["critical"] = True
            changed.append(record["id"])
    if changed:
        Path(path).write_text(json.dumps(records, indent=2, ensure_ascii=False) + "\n",
                              encoding="utf-8")
    return {"changed": changed, "critical": critical_ids(records), "risks": risks}


def check_critical_trusted(records, require_validated):
    """
    Raise a ValueError when a critical question is checked less than the level asks: it must
    never be left out of a score without a word.

    Args:
        records: the golden questions.
        require_validated: a level of trust.py (True, "batch", "judged", "auto" or False).
    """
    waiting = [record for record in records if record.get("critical") is True
               and not is_trusted(record, require_validated)]
    if waiting:
        shown = ", ".join(f"{record['id']} ({why_untrusted(record)})" for record in waiting)
        raise ValueError(f"critical questions not checked enough to score with: {shown}. "
                         "Judge or review them first")


def critical_results(golden, outcomes):
    """
    The release gate: how the critical questions did, or None when none is marked.

    Args:
        golden: the golden questions (a list) or None.
        outcomes: the analysis "outcomes": [{"id", "passed": True, False or None}].
    """
    wanted = critical_ids(golden or [])
    if not wanted:
        return None
    passed = {item["id"]: item["passed"] for item in outcomes or []}
    return {"critical": len(wanted),
            "passed": [qid for qid in wanted if passed.get(qid) is True],
            "failed": [qid for qid in wanted if passed.get(qid) is False],
            "unknown": [qid for qid in wanted if qid in passed and passed[qid] is None],
            "not_asked": [qid for qid in wanted if qid not in passed]}


def critical_lines(gate, failures=None):
    """
    The gate as lines of text for the terminal ([] when no question is critical).

    Args:
        gate: critical_results()'s result, or None.
        failures: the analysis "failures", to show the failure code of each failed question.
    """
    if not gate:
        return []
    codes = {item["id"]: item["code"] for item in failures or []}
    blocked = len(gate["failed"]) + len(gate["unknown"]) + len(gate["not_asked"])
    lines = [f"Critical questions: {len(gate['passed'])} of {gate['critical']} passed"
             + (f", {blocked} block the release" if blocked else "")]
    lines += [f"  {qid}: failed ({codes.get(qid, 'failed')})" for qid in gate["failed"]]
    lines += [f"  {qid}: result unknown (no answer label to tell)" for qid in gate["unknown"]]
    lines += [f"  {qid}: not asked" for qid in gate["not_asked"]]
    return lines


def gate_blocks(gate):
    """True when a critical question failed, has no known result, or was not asked."""
    return bool(gate and (gate["failed"] or gate["unknown"] or gate["not_asked"]))
