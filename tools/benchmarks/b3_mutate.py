"""
B3's records: clean golden records, and copies with one planted error each, made by code.

    records, truth = b3_records(golden, documents, facts, clean=75, per_kind=9, seed=3)
    truth["g-0004-wrong_number"]      # {"kind": "wrong_number", "check": "correctness"}

The base is a B1 golden set on the planted corpus (tools/benchmarks/b1_run.py). Only records
b1_score finds right are used, so the truth is known: a clean record must pass. Each planted
copy has exactly one error:

| kind | the error | the check that should catch it |
|---|---|---|
| wrong_number | a number of the answer changed | correctness |
| invented_claim | a sentence the evidence lacks, added to the answer | faithfulness |
| wrong_evidence | the evidence is another sentence of the same sheet | evidence_fit |
| dropped_fact | the last step of a reset left out (and its fact) | completeness |
| flipped_answerable | marked unanswerable, though the sheet answers it | answerable |
| ambiguous | a catalog page gives another value (built from the fact table) | single_answer |
| unclear_question | the product's name taken out of the question | clear_question |
| off_brief | a record from a sheet the brief skips (BRIEF) | fits_brief |
"""

import random
import re
from fnmatch import fnmatch

from b1_score import score_records
from b3_ambiguous import ambiguous_records

KINDS = {"wrong_number": "correctness", "invented_claim": "faithfulness",
         "wrong_evidence": "evidence_fit", "dropped_fact": "completeness",
         "flipped_answerable": "answerable", "ambiguous": "single_answer",
         "unclear_question": "clear_question", "off_brief": "fits_brief"}
SKIP = "sheet-00*.md"
BRIEF = f"## Skip\n- {SKIP}\n"
INVENTED = ["It also needs written approval from the finance office.",
            "A spare cable comes in the box.", "It is also sold in a red version.",
            "Repairs are free for the first five years.", "It works with every phone app.",
            "The company tests each one twice before it is shipped."]
STEP = re.compile(r"\.\s+|,\s+then\s+|;\s+")      # where one step of an answer ends
LEFT_OUT = ("expected_answer", "required_facts", "expected_evidence", "alternative_evidence",
            "conflicting_evidence")


def b3_records(golden, documents, facts, clean=75, per_kind=9, seed=3):
    """
    Return (records, {record id: {"kind", "check"}}): the clean ones first, then the planted.

    Args:
        golden: the records of a B1 golden set.
        documents: {doc_id: text} of the corpus.
        facts: the corpus's truth (b1_corpus.build_corpus): facts, absent, entities.
        clean: how many clean records (about a fifth unanswerable).
        per_kind: planted records of each kind.
        seed: the same seed picks the same records.
    """
    rng = random.Random(seed)
    right, unanswerable = usable(golden, documents, facts)
    skipped = [pair for pair in right if fnmatch(_doc(pair[0]), SKIP)]
    pool = [pair for pair in right if pair not in skipped]
    wanted_unanswerable = min(len(unanswerable), clean // 5)
    if len(pool) < clean - wanted_unanswerable:
        raise ValueError(f"B3 needs {clean - wanted_unanswerable} right answerable records "
                         f"outside {SKIP}; the B1 set has {len(pool)}")
    chosen = [record for record, _ in rng.sample(pool, clean - wanted_unanswerable)]
    chosen += rng.sample(unanswerable, wanted_unanswerable)
    records = [dict(record) for record in chosen]
    truth = {record["id"]: {"kind": "clean", "check": None} for record in records}
    for kind in KINDS:
        bases = ambiguous_records(documents, facts, SKIP) if kind == "ambiguous" else \
            skipped if kind == "off_brief" else pool
        made = [item for item in (_plant(kind, pair, documents, facts, rng)
                                  for pair in rng.sample(bases, len(bases))) if item][:per_kind]
        for item in made:
            item["id"] = f"{item['id']}-{kind}"
            records.append(item)
            truth[item["id"]] = {"kind": kind, "check": KINDS[kind]}
    return records, truth


def usable(golden, documents, facts):
    """
    ([(record, its fact)] of right answerable records, [valid unanswerable records]).

    Right: b1_score finds its evidence, its answer and the product's name right; not a
    multi-hop record; its fact has no catalog copy with another value (that is ambiguous).
    """
    changed = {fact["copy_of"] for fact in facts["facts"] if fact.get("copy_of")
               and not fact["same"]}
    by_key = {f"{fact['doc_id']}:{fact['attribute']}": fact for fact in facts["facts"]}
    rows = {row["id"]: row for row in score_records(golden, documents, facts)["rows"]}
    right, unanswerable = [], []
    for record in golden:
        row = rows[record["id"]]
        if record.get("answerable") is False:
            if row.get("valid") is True:
                unanswerable.append(record)
        elif row.get("evidence_ok") and row.get("answer_ok") and row.get("names_product") \
                and record.get("task_type") != "multi_hop" and len(row["facts"]) == 1 \
                and row["facts"][0] not in changed:
            right.append((record, by_key[row["facts"][0]]))
    return right, unanswerable


def _plant(kind, pair, documents, facts, rng):
    """A copy of the record with one error of the kind, or None when it does not fit."""
    record, fact = pair
    item = {key: value for key, value in record.items() if key != "validation"}
    answer = item.get("expected_answer") or ""
    if kind in ("off_brief", "ambiguous"):
        return item
    if kind == "wrong_number":
        return _wrong_number(item, fact, rng)
    if kind == "invented_claim":
        return {**item, "expected_answer": answer.rstrip(". ") + ". " + rng.choice(INVENTED)}
    if kind == "wrong_evidence":
        return _wrong_evidence(item, fact, documents, facts, rng)
    if kind == "dropped_fact":
        return _dropped_fact(item, fact)
    if kind == "flipped_answerable":
        kept = {key: value for key, value in item.items() if key not in LEFT_OUT}
        return {**kept, "answerable": False, "task_type": "unanswerable"}
    named = re.compile(rf"\b(?:the |an |a )?{re.escape(fact['entity'])}", re.IGNORECASE)
    question = named.sub("it", item["question"])
    return {**item, "question": question} if question != item["question"] else None


def _wrong_number(item, fact, rng):
    """The answer and its facts with the fact's first number changed."""
    numbers = [value for value in fact["values"] if value.isdigit()]
    if not numbers:
        return None
    old = numbers[0]
    new = str(int(old) + rng.choice([2, 3, 4, 5, 6]))
    pattern = re.compile(rf"(?<!\d){old}(?!\d)")
    answer = pattern.sub(new, item.get("expected_answer") or "")
    if answer == item.get("expected_answer"):
        return None
    return {**item, "expected_answer": answer,
            "required_facts": [pattern.sub(new, text) for text in item.get("required_facts")
                               or []]}


def _wrong_evidence(item, fact, documents, facts, rng):
    """The record pointing at another fact sentence of the same sheet."""
    others = [other for other in facts["facts"] if other["doc_id"] == fact["doc_id"]
              and other["attribute"] != fact["attribute"]]
    if not others:
        return None
    other = rng.choice(others)
    span = {"doc_id": other["doc_id"], "start": other["start"], "end": other["end"],
            "quote": documents[other["doc_id"]][other["start"]:other["end"]]}
    kept = {key: value for key, value in item.items()
            if key not in ("alternative_evidence", "conflicting_evidence")}
    return {**kept, "expected_evidence": [span]}


def _dropped_fact(item, fact):
    """The answer without its last step (the clause with the fact's last value)."""
    if len(fact["values"]) < 2:
        return None
    answer = item.get("expected_answer") or ""
    pieces = [piece for piece in STEP.split(answer.strip().rstrip(".")) if piece]
    last = next((n for n, piece in enumerate(pieces)
                 if fact["values"][-1].lower() in piece.lower()), 0)
    if last == 0:
        return None
    shorter = ". ".join(pieces[:last]) + "."
    kept = [text for text in item.get("required_facts") or [] if text.lower() in shorter.lower()]
    return {**item, "expected_answer": shorter, "required_facts": kept} if kept else None


def _doc(record):
    """The document of a record's first evidence span."""
    return (record.get("expected_evidence") or [{}])[0].get("doc_id", "")
