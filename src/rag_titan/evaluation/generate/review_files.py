"""
The files of a review or an audit: saved after every decision, never half-written.

    records = load_records("golden.json")      # golden.original.json keeps the first version
    save_records("golden.json", records)        # a temporary file, then one rename
    reject("golden.json", record, "wrong year") # golden.rejected.jsonl gets it, with the reason

A reviewed golden set is hours of work. Each decision is written at once, so quitting, a crash
or Ctrl-C loses nothing; the rename makes each write all or nothing; the original stays next
to it, and a rejected question is moved out, not deleted.
"""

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


def human_checked(record, edited=False):
    """
    The record as a person confirmed it: validated, with the method and what the models said
    (an edit drops the judge's verdict: it was about the old answer).

    Args:
        record: the golden question.
        edited: True when the person changed its answer or facts.
    """
    before = record.get("validation") if isinstance(record.get("validation"), dict) else {}
    validation = {"method": "human", "edited": edited}
    if before.get("method") in ("auto", "batch"):
        validation["auto_confidence"] = before.get("confidence")
    if isinstance(before.get("judge"), dict) and not edited:
        validation["judge"] = before["judge"]         # what the judge said stays visible
    checked = {key: value for key, value in record.items() if key not in ("decision", "note")}
    return {**checked, "validated": True, "validation": validation}
