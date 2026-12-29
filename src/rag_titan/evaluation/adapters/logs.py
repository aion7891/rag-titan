"""
Evaluate a RAG from its logs: no live system is needed.

    runs = runs_from_jsonl("production_logs.jsonl",
                           rename={"query": "question", "response": "answer", "docs": "retrieved"})
    report = evaluate_logs(runs, "golden.json", files=["docs/"])

A log line is one JSON object for one question: its "id" or "question" (to find the golden
question), and what the system produced, under the names of RagAdapter ("answer", "retrieved",
"context", latencies, ...). `rename` maps your own field names onto those. Logged questions
are matched to the golden ones; golden questions without a logged run are left out and named.
"""

import json
from pathlib import Path

from rag_titan.evaluation.adapters.base import OUTPUT_KEYS, RagAdapter
from rag_titan.evaluation.adapters.evaluate import evaluate_any, shown_text
from rag_titan.evaluation.golden import load_golden

MATCH_KEYS = ("id", "question")


def runs_from_jsonl(path, rename=None):
    """
    Read a JSON Lines log: one run per line, with rag-titan's names after `rename`.

    Args:
        path: the .jsonl file.
        rename: {your field name: rag-titan's name}, e.g. {"response": "answer"}.
    """
    rename = rename or {}
    if not isinstance(rename, dict) or not all(isinstance(k, str) and isinstance(v, str)
                                               for k, v in rename.items()):
        raise ValueError("rename must be a dict {your field name: rag-titan's name}")
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Log file not found: {path}")

    runs = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if line.strip():
            runs.append(_line(line, rename, f"{path} line {number}"))
    if not runs:
        raise ValueError(f"{path} has no runs: write one JSON object per line")
    return runs


def _line(line, rename, where):
    """Read and check one log line."""
    try:
        run = json.loads(line)
    except json.JSONDecodeError as error:
        raise ValueError(f"{where}: not valid JSON ({error.msg})")
    if not isinstance(run, dict):
        raise ValueError(f"{where}: must be a JSON object")
    run = {rename.get(key, key): value for key, value in run.items()}
    unknown = sorted(set(run) - set(OUTPUT_KEYS) - set(MATCH_KEYS))
    if unknown:
        raise ValueError(f"{where}: unknown fields {unknown}; map them with rename, e.g. "
                         f"rename={{'{unknown[0]}': 'answer'}}. rag-titan's names: "
                         f"{list(MATCH_KEYS) + list(OUTPUT_KEYS)}")
    if run.get("id") is None and not run.get("question"):
        raise ValueError(f"{where}: needs the question's 'id' or its 'question' text")
    return run


class LoggedRag(RagAdapter):
    """A RagAdapter that answers from logged runs instead of a live system."""

    measures_time = False       # a log's latency is what it recorded, not the time to look it up

    def __init__(self, answers):
        self.answers = answers

    def run(self, question):
        """Return the logged output of this question."""
        return self.answers[question.strip()]


def evaluate_logs(runs, golden, files=None, documents=None, k=5, require_validated=False,
                  baseline=None, show=True):
    """
    Evaluate logged runs on a golden set, as evaluate_any() evaluates a live system.

    Args:
        runs: the logged runs (runs_from_jsonl() reads them from a file).
        golden: path to a golden set, or a list of golden questions.
        files: file or folder paths of the source documents (as in evaluate_any()).
        documents: instead of files: {doc_id: text}, or a function doc_id -> text.
        k: how many retrieved results are scored per question.
        require_validated: True, "batch", "judged", "auto" or False, as in
            evaluate_any().
        baseline: an earlier report (path or dict) to compare with.
        show: print the summary.
    """
    records = load_golden(golden)
    answers = _match(runs, records)
    asked = [record for record in records if record["id"] in answers]
    rag = LoggedRag({record["question"].strip(): answers[record["id"]] for record in asked})
    report = evaluate_any(rag, asked, files, documents, k, 1, require_validated, baseline,
                          show=False)
    left_out = [record["id"] for record in records if record["id"] not in answers]
    if left_out:
        report["warnings"].insert(0, f"{len(left_out)} golden questions have no logged run and "
                                     f"were left out: {', '.join(map(str, left_out[:10]))}")
    if show:
        print(shown_text(report))
    return report


def _match(runs, records):
    """Return {golden id: the logged output}, refusing unknown and repeated questions."""
    by_id = {record["id"]: record for record in records}
    by_text = {}
    for record in records:
        if by_text.setdefault(record["question"].strip(), record) is not record:
            other = by_text[record["question"].strip()]["id"]
            raise ValueError(f"Golden questions {other!r} and {record['id']!r} have the same "
                             "text: logs cannot tell them apart")
    answers, first = {}, {}
    for number, run in enumerate(runs, start=1):
        record = by_id.get(run.get("id")) or by_text.get(str(run.get("question", "")).strip())
        if record is None:
            raise ValueError(f"Logged run {number}: no golden question with this id or question")
        if record["id"] in answers:
            raise ValueError(f"Golden question {record['id']!r} is in the logs twice "
                             f"(runs {first[record['id']]} and {number})")
        answers[record["id"]] = {key: value for key, value in run.items() if key not in MATCH_KEYS}
        first[record["id"]] = number
    return answers
