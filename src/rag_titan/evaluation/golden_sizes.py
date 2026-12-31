"""
Evidence sizes: how the gold evidence of a question is spread in its document, by code.

    evidence_size(record, documents)    # "short", "long", "crossing" or None
    label_sizes("golden.json", documents)

    short     one sentence of at most 25 words            "within 24 hours"
    long      more: several sentences, a list, a table     "upload receipts, add the number, ..."
    crossing  it crosses a blank line or a heading        the real test of chunk size and overlap

A chunker that keeps short evidence whole may still cut long or crossing evidence, so a report
sliced by "evidence_size" shows where chunking breaks. A question with several evidence spans
gets the size of its biggest one; a question without expected_evidence (or that the documents
cannot answer) has no size.
"""

import re

from rag_titan.evaluation.golden_metadata import EVIDENCE_SIZES
from rag_titan.evaluation.stages.spans import evidence_spans

SIZES = EVIDENCE_SIZES
MAX_SHORT_WORDS = 25
BLANK_LINE = re.compile(r"\n[ \t]*\n")
HEADING = re.compile(r"\n[ \t]*#{1,6}[ \t]")
SENTENCE_END = re.compile(r"[.!?][\"')\]]*\s+\S")


def evidence_size(record, documents):
    """
    The size of the record's gold evidence, or None when it has none that can be placed.

    Args:
        record: one golden question.
        documents: {doc_id: text} of the documents it quotes.
    """
    evidence = record.get("expected_evidence")
    if record.get("answerable") is False or not evidence:
        return None
    try:
        spans = evidence_spans(evidence, documents)
    except ValueError:
        return None                        # a quote not found: check_golden reports it
    sizes = [_size(documents[doc_id][start:end]) for doc_id, start, end in spans]
    return max(sizes, key=SIZES.index) if sizes else None


def _size(text):
    """The size of one piece of evidence text."""
    text = text.strip()
    if BLANK_LINE.search(text) or HEADING.search(text):
        return "crossing"
    if "\n" in text or len(text.split()) > MAX_SHORT_WORDS or SENTENCE_END.search(text):
        return "long"
    return "short"


def with_size(record, documents):
    """
    The record with "evidence_size" set from its evidence (removed when it has no size).

    Args:
        record: one golden question.
        documents: {doc_id: text} of the documents it quotes.
    """
    size = evidence_size(record, documents)
    labelled = {key: value for key, value in record.items() if key != "evidence_size"}
    if size:
        labelled["evidence_size"] = size
    return labelled


def label_sizes(path, documents):
    """
    Write "evidence_size" on every question of the golden file; return the counts.

    Args:
        path: the golden JSON file (golden.original.json keeps the first version).
        documents: {doc_id: text} of the documents it quotes.

    Returns:
        {"short", "long", "crossing", "none"}: how many questions got each size, and how many
        have none (no evidence, or it cannot be placed).
    """
    # imported here: the generator imports this module, and review_files is in its package
    from rag_titan.evaluation.generate.review_files import load_records, save_records
    records = [with_size(record, documents) for record in load_records(path)]
    save_records(path, records)
    return size_counts(records)


def size_counts(records, documents=None):
    """
    {"short", "long", "crossing", "none"} over the answerable records: their "evidence_size",
    or the size worked out from the documents when they are given.

    Args:
        records: the golden questions.
        documents: {doc_id: text}, or None to read the records' labels only.
    """
    counts = {size: 0 for size in (*SIZES, "none")}
    for record in records:
        if record.get("answerable") is False:
            continue
        size = evidence_size(record, documents) if documents else record.get("evidence_size")
        counts[size if size in SIZES else "none"] += 1
    return counts
