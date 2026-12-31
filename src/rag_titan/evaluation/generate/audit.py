"""
Audit a generated golden set: check a random sample, and accept the whole batch if it is good.

    from rag_titan.evaluation.generate.audit import audit_golden

    result = audit_golden("golden.json", size=100)
    result["error_upper"]    # the error rate is at most this, with 95% confidence

Reviewing 500 questions takes a day; checking 100 of them takes an hour. The sample is drawn
at random within each question type (so every type is checked), and the Wilson bound says how
high the error rate of the whole batch can be: 0 wrong out of 100 means at most 3.7%, 3 wrong
at most 8.5%. At 10% or less, every question the generator accepted gets
{"method": "batch", "error_upper": ...}, which require_validated="batch" accepts. Checked
questions are validated (or rejected when wrong) like in a review.
"""

import random
from datetime import datetime

from rag_titan.evaluation.analysis.intervals import wilson_interval
from rag_titan.evaluation.generate.review_files import (
    human_checked,
    load_records,
    reject,
    save_records,
    signed,
)
from rag_titan.evaluation.generate.review_screen import screen
from rag_titan.evaluation.trust import AUTO_MIN, MAX_BATCH_ERROR

CHOICES = "(c) correct  (w) wrong  (q) quit"


def audit_golden(path, size=100, seed=0, ask=None, show=None, batch=None, by=None):
    """
    Check a stratified random sample of the accepted questions; return the outcome.

    Args:
        path: the golden JSON file; it is updated after each decision.
        size: how many questions to check (all of them when the batch is smaller).
        seed: the same seed draws the same sample.
        ask: a function like input() that returns the typed line; default input().
        show: a function like print(); default print().
        batch: the batch's name; default "audit-" and the date and time.
        by: the reviewer's name, kept with each decision and the batch; None: none.

    Returns:
        {"judged", "wrong", "error_upper", "accepted", "batch", "marked", "pool"}.
    """
    if not isinstance(size, int) or isinstance(size, bool) or size < 1:
        raise ValueError(f"size must be a whole number of at least 1, got {size!r}")
    ask, show = ask or input, show or print
    records = load_records(path)
    pool = [record["id"] for record in records if _accepted_by_models(record)]
    if not pool:
        raise ValueError("No question to audit: an audit checks the questions the generator "
                         "accepted and no person validated yet")
    by_id = {record["id"]: record for record in records}
    sample = stratified_sample([by_id[record_id] for record_id in pool], size, seed)
    judged, wrong = _judge(path, records, sample, ask, show, by)
    if not judged:
        show("\nNothing was checked: the batch is unchanged.")
        return {"judged": 0, "wrong": 0, "error_upper": None, "accepted": False,
                "batch": None, "marked": 0, "pool": len(pool)}
    upper = wilson_interval(wrong, judged)[1]
    name = batch or datetime.now().strftime("audit-%Y%m%d-%H%M%S")
    marked = _mark_batch(path, name, upper, (judged, wrong), by) if upper <= MAX_BATCH_ERROR \
        else 0
    show(_verdict(judged, wrong, upper, marked, name))
    return {"judged": judged, "wrong": wrong, "error_upper": upper,
            "accepted": upper <= MAX_BATCH_ERROR, "batch": name if marked else None,
            "marked": marked, "pool": len(pool)}


def stratified_sample(records, size, seed):
    """
    Return size records (all when there are fewer), drawn at random within each task_type in
    proportion to it, in a shuffled order. Every type gets at least one, so with more types
    than size the sample holds one of each.
    """
    rng = random.Random(seed)
    groups = {}
    for record in records:
        groups.setdefault(record.get("task_type") or "fact", []).append(record)
    if size >= len(records):
        chosen = list(records)
    else:
        shares = _shares({kind: len(group) for kind, group in groups.items()}, size)
        chosen = [record for kind, group in sorted(groups.items())
                  for record in rng.sample(group, min(shares[kind], len(group)))]
    rng.shuffle(chosen)
    return chosen


def _shares(counts, size):
    """
    How many to draw from each type: its share of size rounded down (at least 1), then one
    more for the types with the largest remainders until there are size in all.
    """
    total = sum(counts.values())
    exact = {kind: size * count / total for kind, count in counts.items()}
    shares = {kind: min(counts[kind], max(1, int(value))) for kind, value in exact.items()}
    by_remainder = sorted(sorted(counts), key=lambda kind: exact[kind] - int(exact[kind]),
                          reverse=True)
    while sum(shares.values()) < size:
        for kind in by_remainder:
            if sum(shares.values()) < size and shares[kind] < counts[kind]:
                shares[kind] += 1
    return shares


def _accepted_by_models(record):
    """True for a question the generator accepted and no person validated."""
    validation = record.get("validation") if isinstance(record.get("validation"), dict) else {}
    confidence = validation.get("confidence")
    return record.get("validated") is not True and validation.get("method") == "auto" \
        and isinstance(confidence, (int, float)) and not isinstance(confidence, bool) \
        and confidence >= AUTO_MIN and record.get("decision") != "review"


def _judge(path, records, sample, ask, show, by):
    """Ask about each sampled question, saving as it goes; return (judged, wrong)."""
    judged = wrong = 0
    for number, record in enumerate(sample, start=1):
        show(screen(record, number, len(sample)))
        choice = _choice(ask, show)
        if choice is None:
            break
        records = [human_checked(item, by=by) if item is record else item for item in records] \
            if choice == "c" else [item for item in records if item is not record]
        if choice != "c":
            reject(path, record, choice)
            wrong += 1
        save_records(path, records)
        judged += 1
    return judged, wrong


def _choice(ask, show):
    """Return "c", the reason a question is wrong, or None to stop (q, Ctrl-D, Ctrl-C)."""
    while True:
        try:
            choice = ask(f"  {CHOICES}: ").strip().lower()
            if choice in ("c", "q"):
                return None if choice == "q" else "c"
            if choice == "w":
                return ask("  What is wrong? ").strip() or "marked wrong in an audit"
            show(f"  Type one letter: {CHOICES}")
        except (EOFError, KeyboardInterrupt):
            return None


def _mark_batch(path, name, upper, counts, by):
    """Mark every question the models accepted as part of the accepted batch; return how many."""
    (judged, wrong), records, marked = counts, load_records(path), 0
    for record in records:
        if _accepted_by_models(record):
            record["validation"] = signed({"method": "batch", "batch": name,
                                           "error_upper": round(upper, 4), "sample": judged,
                                           "errors": wrong,
                                           "confidence": record["validation"]["confidence"]},
                                          by)
            marked += 1
    save_records(path, records)
    return marked


def _verdict(judged, wrong, upper, marked, name):
    """The lines printed at the end of an audit."""
    lines = [f"\nAudit: {judged} checked, {wrong} wrong: the error rate of the batch is at "
             f"most {upper:.1%} (95% confidence)."]
    if marked:
        lines.append(f"Accepted (10% or less): {marked} questions marked as batch {name!r}; "
                     "evaluate with require_validated=\"batch\".")
    else:
        lines.append("Not accepted (over 10%): check more questions, or review them one by "
                     "one with: rag-titan golden review FILE")
    return "\n".join(lines)
