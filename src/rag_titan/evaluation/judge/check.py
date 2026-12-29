"""
`golden judge --check`: prove with no model that every verdict is up to date (for CI).

    result = check_verdicts("golden.json", files=["docs/"])
    result["problems"]      # [] when every verdict still holds

A verdict is up to date when its key (results.verdict_key: the record, what the judges read,
the code checks, the brief, the prompt versions and the models) is the one it was judged with,
and the record's own judge block says the same. The same key means the same replies, so the
same verdict: there is nothing to ask a model. Without files, the paths golden.judge.json
keeps are read; without a brief, the brief file it names.
"""

from pathlib import Path

from rag_titan.evaluation.brief import load_brief
from rag_titan.evaluation.generate.passages import split_passages
from rag_titan.evaluation.golden import load_golden
from rag_titan.evaluation.judge.inputs import judge_texts
from rag_titan.evaluation.judge.results import load_verdicts, verdicts_path
from rag_titan.evaluation.judge.run import prepare_record
from rag_titan.evaluation.verify.index import PassageIndex


def check_verdicts(golden, files=None, documents=None, brief=None):
    """
    Return {"checked", "problems": [{"id", "problem"}]}: a problem for every record whose
    verdict is missing or out of date.

    Args:
        golden: the golden JSON file.
        files: file or folder paths of the documents; None reads the ones golden.judge.json
            names.
        documents: instead of files: {doc_id: text}.
        brief: the brief file or text; None reads the brief file golden.judge.json names.
    """
    path = Path(golden)
    records, data = load_golden(path), load_verdicts(path)
    if data is None:
        raise ValueError(f"No {verdicts_path(path).name} next to {path}: judge the set first "
                         f"(rag-titan golden judge {path} --files ...)")
    if files is None and documents is None:
        files = data.get("files")
    texts, loaded = judge_texts(files, documents), load_brief(_brief(brief, data))
    index = PassageIndex([p for name, text in sorted(texts.items())
                          for p in split_passages(name, text)])
    problems = []
    for record in records:
        problem = _problem(record, data["records"].get(record["id"]), texts, index,
                           (loaded, data.get("models") or {}))
        if problem:
            problems.append({"id": record["id"], "problem": problem})
    return {"checked": len(records), "problems": problems}


def _brief(brief, data):
    """The brief to check with: the one given, else the file the verdicts name."""
    stored = data.get("brief") or {}
    if brief is not None or not stored:
        return brief
    if not stored.get("path"):
        raise ValueError("The set was judged with a brief given as text: pass the same brief")
    return stored["path"]


def _problem(record, entry, texts, index, judged):
    """
    What is wrong with one record's verdict, or None when it is up to date.

    Args:
        record: the golden record.
        entry: its entry in golden.judge.json, or None.
        texts: {doc_id: text}.
        index: their PassageIndex.
        judged: (the loaded brief, {role: model id} the set was judged with).
    """
    if entry is None:
        return "not judged yet"
    brief, ids = judged
    key = prepare_record(record, texts, index, brief, ids)["key"]
    if key != entry.get("key"):
        return ("changed since judged (the record, its documents, the brief, the prompts or "
                "the models): judge it again")
    validation = record.get("validation") if isinstance(record.get("validation"), dict) else {}
    block = validation.get("judge") if isinstance(validation.get("judge"), dict) else {}
    if block.get("key") != key or block.get("status") != entry.get("status"):
        return "its judge block in the golden file does not match golden.judge.json"
    return None
