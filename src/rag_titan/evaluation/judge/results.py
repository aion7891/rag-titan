"""
What the golden judge writes: a block in each record and golden.judge.json next to the set.

    golden.json         each record: "validation": {..., "judge": {"status": "pass", ...}}
    golden.judge.json   every verdict with the labels behind it, the models, prompts and brief

A verdict's key is a hash of everything it depends on: the record, what the judges read (the
passages and the code checks), the brief, the prompt versions and the models. The same key
means the same verdict, so a rerun reuses it with no model call, and `golden judge --check`
can prove in CI, with no model, that no verdict is out of date.
"""

import hashlib
import json
import os
from pathlib import Path

from rag_titan.evaluation.generate.review_files import save_records
from rag_titan.evaluation.judge.prompts import VERSIONS
from rag_titan.evaluation.trust import record_fingerprint

FORMAT = 1
ENTRY_KEYS = ("status", "score", "scores", "reasons", "decided_by")
RUN_ONLY = ("judged", "calls", "stopped")     # differ between runs: not kept, so a rerun of
                                              # the same set writes the same file


def verdict_key(record, message, code, brief, models):
    """
    The hash of everything one verdict depends on.

    Args:
        record: the golden record.
        message: the text the judges read (view.render_view of its judge_view).
        code: its code_checks() result.
        brief: the loaded brief, or None.
        models: {role: model id}.
    """
    parts = {"record": record_fingerprint(record), "message": message,
             "code": code["checks"], "claims": code["claims"], "brief": brief_hash(brief),
             "prompts": dict(VERSIONS), "models": models}
    text = json.dumps(parts, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def brief_hash(brief):
    """The brief's hash, or None without a brief."""
    return brief.get("hash") if isinstance(brief, dict) else None


def entry_of(verdict, key):
    """
    The verdict as golden.judge.json keeps it: the outcome, its key and the labels behind it.

    Args:
        verdict: a panel.judge_record() result.
        key: its verdict_key().
    """
    return {"key": key, **{name: verdict[name] for name in ENTRY_KEYS},
            "labels": verdict["labels"], "calls": verdict["calls"]}


def judge_block(entry, record, models, brief):
    """
    The "judge" block of the record's validation: the outcome, never the labels.

    Args:
        entry: the record's entry_of().
        record: the golden record (its fingerprint says which version was judged).
        models: {role: model id}.
        brief: the loaded brief, or None.
    """
    return {**{name: entry[name] for name in ENTRY_KEYS}, "models": dict(models),
            "prompts": dict(VERSIONS), "brief": brief_hash(brief), "key": entry["key"],
            "record": record_fingerprint(record)}


def with_judge(record, block):
    """The record with the judge's block in its validation; "validated" is a person's only."""
    before = record.get("validation") if isinstance(record.get("validation"), dict) else {}
    return {**record, "validation": {**before, "judge": block}}


def current_block(record, entry, keys, ids, brief):
    """
    The record with its judge block when its verdict is up to date, else as it is.

    Args:
        record: the golden record.
        entry: its verdict entry, or None.
        keys: {record id: its current verdict key}.
        ids: {role: model id}.
        brief: the loaded brief, or None.
    """
    if entry is None or entry.get("key") != keys[record["id"]]:
        return record
    return with_judge(record, judge_block(entry, record, ids, brief))


def save_judged(path, records, entries, run):
    """
    Save the set and golden.judge.json; return that file's path, or None for a list.

    Args:
        path: the golden file, or None.
        records: the records, with their judge blocks.
        entries: {record id: verdict entry}.
        run: what write_verdicts() keeps about the run.
    """
    if path is None:
        return None
    kept = {record["id"]: entries[record["id"]] for record in records
            if record["id"] in entries}
    save_records(path, records)
    return write_verdicts(path, kept, run)


def verdicts_path(path):
    """golden.judge.json for golden.json."""
    path = Path(path)
    return path.with_name(f"{path.stem}.judge.json")


def load_verdicts(path):
    """
    The verdicts file of a golden set, or None when there is none yet.

    Args:
        path: the golden JSON file (not the verdicts file).
    """
    found = verdicts_path(path)
    if not found.is_file():
        return None
    try:
        data = json.loads(found.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"{found} is not valid JSON (line {error.lineno}): {error.msg}")
    if not isinstance(data, dict) or data.get("version") != FORMAT \
            or not isinstance(data.get("records"), dict):
        raise ValueError(f"{found} is not a golden judge file of version {FORMAT}: delete it "
                         "and judge again")
    return data


def write_verdicts(path, entries, run):
    """
    Write golden.judge.json in one step (a crash leaves the old file or the new one).

    Args:
        path: the golden JSON file.
        entries: {record id: entry_of()}.
        run: {"models": {role: model id}, "brief": the loaded brief or None, "brief_file":
            its path or None, "files": the document paths or None, "summary": the summary}.
    """
    target = verdicts_path(path)
    brief = {"path": run.get("brief_file"), "hash": brief_hash(run.get("brief"))} \
        if run.get("brief") else None
    data = {"version": FORMAT, "golden": Path(path).name, "files": run.get("files"),
            "brief": brief, "models": dict(run["models"]), "prompts": dict(VERSIONS),
            "summary": {key: value for key, value in (run.get("summary") or {}).items()
                        if key not in RUN_ONLY}, "records": entries}
    temporary = target.with_name(f".{target.name}.saving")
    temporary.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(temporary, target)
    return target
