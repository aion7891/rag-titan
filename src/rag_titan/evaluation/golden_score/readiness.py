"""
Stage readiness: for each stage of a RAG, are there enough golden questions to score it?

    rows = stage_readiness(records)
    rows[0]   # {"stage": "chunking", "status": "ready", "count": 48,
              #  "note": "48 questions with evidence quotes or spans"}

A stage is "ready" with at least READY_AT questions that carry what it needs, "thin" with
fewer, "missing" with none. The note says what to add when it is not ready. The chunking row
also says how big the evidence is (golden_sizes.py), when the records or the documents tell:
short evidence alone is easy to keep whole, so a chunker is tested by long and crossing ones.
"""

from rag_titan.evaluation.golden_score.parts import MIN_SCENARIO
from rag_titan.evaluation.golden_sizes import size_counts

READY_AT = MIN_SCENARIO
EVIDENCE_KEYS = ("expected_evidence", "expected_chunk_ids", "relevance", "required_evidence_ids")

# stage -> (what it needs, to say in the note, what to add when it is missing)
NEEDS = {
    "chunking": ("questions with evidence quotes or spans",
                 "add expected_evidence quotes: the chunker is scored on keeping them whole"),
    "retrieval": ("questions with gold evidence (also scores reranking and context)",
                  "add expected_evidence quotes or expected_chunk_ids"),
    "answer": ("questions with an expected answer or required facts",
               "add expected_answer and required_facts"),
    "citations": ("questions to check citations with",
                  "add expected_evidence; citations are checked against the gold chunks"),
    "unanswerable": ("questions the documents cannot answer (refusing is right)",
                     "add questions with \"answerable\": false"),
    "multi_hop": ("questions whose answer needs two passages or more",
                  "add multi_hop or comparison questions (\"hops\": 2)"),
}


def stage_readiness(records, documents=None):
    """
    Return one row per stage: {"stage", "status", "count", "note"}.

    Args:
        records: the golden questions.
        documents: {doc_id: text}; when given, the evidence sizes are worked out from them
            (else the records' "evidence_size" labels are read).
    """
    answerable = [record for record in records if record.get("answerable") is not False]
    counts = {
        "chunking": sum(bool(record.get("expected_evidence")) for record in answerable),
        "retrieval": sum(_has_evidence(record) for record in answerable),
        "answer": sum(bool(record.get("expected_answer") or record.get("required_facts"))
                      for record in answerable),
        "citations": sum(bool(record.get("expected_citations")) or _has_evidence(record)
                         for record in answerable),
        "unanswerable": len(records) - len(answerable),
        "multi_hop": sum(_hops(record) >= 2 for record in answerable),
    }
    rows = [_row(stage, count) for stage, count in counts.items()]
    rows[0]["note"] += _sizes_note(size_counts(records, documents), rows[0]["status"])
    return rows


def _sizes_note(sizes, status):
    """What the chunking row adds about evidence sizes ("" when no size is known)."""
    if not sizes["short"] + sizes["long"] + sizes["crossing"]:
        return ""
    note = f" ({sizes['short']} short, {sizes['long']} long, {sizes['crossing']} crossing)"
    if status == "ready" and not sizes["long"] + sizes["crossing"]:
        note += "; add questions with long or crossing evidence: short evidence alone is " \
                "easy to keep whole"
    return note


def _row(stage, count):
    """One readiness row, with the note for its status."""
    needs, add = NEEDS[stage]
    if count == 1:                                   # "1 question with ...", not "1 questions"
        needs = needs.replace("questions", "question", 1)
    if count >= READY_AT:
        return {"stage": stage, "status": "ready", "count": count, "note": f"{count} {needs}"}
    status = "thin" if count else "missing"
    note = f"{count} {needs}; {add} ({READY_AT} or more advised)"
    return {"stage": stage, "status": status, "count": count, "note": note}


def _has_evidence(record):
    """True when the record has gold evidence of any kind."""
    return any(record.get(key) for key in EVIDENCE_KEYS)


def _hops(record):
    """How many passages the answer needs: "hops", else 2 for linked types, else 1."""
    hops = record.get("hops")
    if isinstance(hops, int) and not isinstance(hops, bool):
        return hops
    return 2 if record.get("task_type") in ("multi_hop", "comparison") else 1
