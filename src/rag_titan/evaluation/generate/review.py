"""
Review a golden set in the terminal, one question at a time.

    from rag_titan.evaluation.generate.review import review_golden

    result = review_golden("golden.json")
    # (c) correct  (w) wrong  (e) edit  (s) skip  (q) quit

Questions the golden judge marked "unsure" come first, then "fix", with the judge's reasons on
the screen; the person decides (marking a "fix" question correct asks once more).
Correct marks the question "validated": true with {"method": "human"}. Wrong moves it to
golden.rejected.jsonl with your reason. Edit changes its answer and required facts, then marks
it validated. Suggested answer keys (`rag-titan golden suggest`) are asked about after a question
is marked correct or edited, and alone for a question already validated: accept all, pick or
none (review_keys.py). Every decision is saved at once (see review_files.py): quit any time and run
the command again to go on with the questions that are left.
"""

from rag_titan.evaluation.generate.review_files import (
    human_checked,
    load_records,
    reject,
    save_records,
)
from rag_titan.evaluation.generate.review_keys import accept_keys, choose_keys, has_suggestions
from rag_titan.evaluation.generate.review_screen import edit_answer, judge_status, screen

CHOICES = "(c) correct  (w) wrong  (e) edit  (s) skip  (q) quit"
CONFIRM = "The judge found the problems above. Correct anyway? (y/n): "
FIRST = {"unsure": 0, "fix": 1}      # the judge's doubts first, then the rest in file order


def review_golden(path, ask=None, show=None, by=None):
    """
    Review every golden question no person has validated yet, and the suggested answer keys
    of every question (`rag-titan golden suggest`); return the counts.

    Args:
        path: the golden JSON file; it is updated after each decision.
        ask: a function like input() that returns the typed line; default input().
        show: a function like print(); default print().
        by: the reviewer's name, kept with each decision; None: only the date is kept.

    Returns:
        {"correct", "wrong", "edited", "skipped", "keys", "left", "path"}: "keys" is how many
        questions had their suggestions decided, "left" how many still wait for a person.
    """
    ask, show = ask or input, show or print
    records = load_records(path)
    waiting = [record for record in records if _waiting(record)]
    waiting.sort(key=lambda record: FIRST.get(judge_status(record), 2))
    queue = [record["id"] for record in waiting]
    counts = {"correct": 0, "wrong": 0, "edited": 0, "skipped": 0, "keys": 0}
    for number, record_id in enumerate(queue, start=1):
        record = next(item for item in records if item["id"] == record_id)
        show(screen(record, number, len(queue)))
        records, done, stop = _review_one(path, records, record, (ask, show, by))
        for name in done:
            counts[name] += 1
        if stop:
            break
    left = sum(_waiting(record) for record in records)
    show(f"\nReviewed: {counts['correct']} correct, {counts['edited']} edited, "
         f"{counts['wrong']} wrong, {counts['skipped']} skipped, answer keys of "
         f"{counts['keys']} decided; {left} still to review.")
    return {**counts, "left": left, "path": str(path)}


def _waiting(record):
    """True for a question a person still has to look at: not validated, or with suggestions."""
    return record.get("validated") is not True or has_suggestions(record)


def _review_one(path, records, record, io):
    """
    Decide one question, then its suggested keys; return (records, what was decided, stop).
    A validated question only waits for its suggestions.
    """
    ask, show, by = io
    outcome = "keys" if record.get("validated") is True else _decide(record, ask, show)
    if outcome is None:
        return records, [], True
    done = []
    if outcome != "keys":
        done.append(outcome[0] if isinstance(outcome, tuple) else outcome)
        if outcome != "skipped":
            records = _apply(path, records, record, outcome, by)
        if done[0] in ("skipped", "wrong"):
            return records, done, False
    current = next(item for item in records if item["id"] == record["id"])
    if not has_suggestions(current):
        return records, done, False
    accepted = choose_keys(current, ask, show)
    if accepted is None or accepted == "later":
        return records, done, accepted is None
    records = [accept_keys(item, accepted, by) if item is current else item for item in records]
    save_records(path, records)
    return records, done + ["keys"], False


def _decide(record, ask, show):
    """
    Ask until the person decides; return "correct", "skipped", ("wrong", reason),
    ("edited", record), or None to quit (q, Ctrl-D or Ctrl-C).
    """
    while True:
        try:
            choice = ask(f"  {CHOICES}: ").strip().lower()
            if choice == "c" and judge_status(record) == "fix" and \
                    ask(f"  {CONFIRM}").strip().lower() != "y":
                continue                      # back to the choices
            if choice == "c":
                return "correct"
            if choice == "s":
                return "skipped"
            if choice == "q":
                return None
            if choice == "w":
                return "wrong", ask("  What is wrong? ").strip() or "marked wrong"
            if choice == "e" and record.get("answerable") is False:
                show("  An unanswerable question has no answer to edit: c, w or s.")
            elif choice == "e":
                edited = edit_answer(record, ask, show)
                if edited is not None:
                    return "edited", edited
            else:
                show(f"  Type one letter: {CHOICES}")
        except (EOFError, KeyboardInterrupt):
            return None


def _apply(path, records, record, outcome, by):
    """Write one decision to the file at once; return the new list of records."""
    if outcome == "correct":
        changed = [human_checked(item, by=by) if item is record else item for item in records]
    elif outcome[0] == "edited":
        changed = [human_checked(outcome[1], edited=True, by=by) if item is record else item
                   for item in records]
    else:
        changed = [item for item in records if item is not record]
        reject(path, record, outcome[1])
    save_records(path, changed)
    return changed
