"""
The files of a review or an audit: saved after every decision, never half-written.

    records = load_records("golden.json")      # golden.original.json keeps the first version
    save_records("golden.json", records)        # a temporary file, then one rename
    reject("golden.json", record, "wrong year") # golden.rejected.jsonl gets it, with the reason

A reviewed golden set is hours of work. Each decision is written at once, so quitting, a crash
or Ctrl-C loses nothing; the rename makes each write all or nothing; the original stays next
to it, and a rejected question is moved out, not deleted.

A person's decision keeps the date ("at") and, when you give it, the reviewer's name ("by"):
from --by or the RAG_TITAN_REVIEWER variable, never read from git or the computer.
"""

import datetime
import json
import os
import shutil
from pathlib import Path

from rag_titan.evaluation.golden import load_golden


def load_records(path):
    """
    Return the golden questions of the file, after keeping a copy of the original.

    Args:
        path: the golden JSON file; <name>.original.json is written next to it once.
    """
    path = Path(path)
    records = load_golden(path)
    original = path.with_name(f"{path.stem}.original{path.suffix}")
    if not original.exists():
        shutil.copyfile(path, original)
    return records


def save_records(path, records):
    """Write the questions to path in one step: a crash leaves the old file or the new one."""
    path = Path(path)
    temporary = path.with_name(f".{path.name}.saving")
    temporary.write_text(json.dumps(records, indent=2, ensure_ascii=False) + "\n",
                         encoding="utf-8")
    os.replace(temporary, path)


def reject(path, record, reason):
    """Add a wrong question and the reason to <name>.rejected.jsonl; return that path."""
    path = Path(path)
    rejected = path.with_name(f"{path.stem}.rejected.jsonl")
    with rejected.open("a", encoding="utf-8") as file:
        file.write(json.dumps({"reason": reason, "record": record}, ensure_ascii=False) + "\n")
    return rejected


REVIEWER_VARIABLE = "RAG_TITAN_REVIEWER"
MAX_NAME = 80


def reviewer_name(given=None):
    """
    The reviewer's name to record: the one given, else RAG_TITAN_REVIEWER, else None.

    Args:
        given: the name typed with --by, or None.
    """
    name = given if given is not None else os.environ.get(REVIEWER_VARIABLE)
    if name is None or not name.strip():
        return None
    name = name.strip()
    if len(name) > MAX_NAME or any(char in name for char in "\r\n\t"):
        raise ValueError(f"The reviewer's name must be one line of at most {MAX_NAME} "
                         "characters")
    return name


def today():
    """Today's date as text, e.g. "2027-01-05": when a person decided."""
    return datetime.date.today().isoformat()


def signed(block, by):
    """
    The block with the date of the decision, and the reviewer's name when there is one.

    Args:
        block: a dict such as the record's new "validation".
        by: the reviewer's name, or None.
    """
    return {**block, "at": today(), **({"by": by} if by else {})}


def human_checked(record, edited=False, by=None):
    """
    The record as a person confirmed it: validated, with the method and what the models said
    (an edit drops the judge's verdict: it was about the old answer).

    Args:
        record: the golden question.
        edited: True when the person changed its answer or facts.
        by: the reviewer's name, or None.
    """
    before = record.get("validation") if isinstance(record.get("validation"), dict) else {}
    validation = signed({"method": "human", "edited": edited}, by)
    if before.get("method") in ("auto", "batch"):
        validation["auto_confidence"] = before.get("confidence")
    if isinstance(before.get("judge"), dict) and not edited:
        validation["judge"] = before["judge"]         # what the judge said stays visible
    checked = {key: value for key, value in record.items() if key not in ("decision", "note")}
    return {**checked, "validated": True, "validation": validation}
