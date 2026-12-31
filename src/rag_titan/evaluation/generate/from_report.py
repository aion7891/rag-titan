"""
New test questions where a report says the pipeline broke.

    from rag_titan.evaluation.generate.from_report import golden_from_report

    result = golden_from_report("rag_report.json", "golden.json", files=["docs/"],
                                llm=OllamaLLM("gemma4:latest"))
    result["path"]            # golden.from-report.json: drafts for `rag-titan golden review`

A question that failed once may fail for a reason that is still there. For each failed
answerable question of the report, two drafts are written with the generator's own steps:
  a rewrite     the same question in other words (rewrites.py): is the pipeline fragile?
                (a question already far from its evidence's words gets the keyword rewrite)
  a near miss   one detail changed so the documents no longer answer it (unanswerable.py):
                does the pipeline admit it does not know, or does it answer anyway?
Both are checked like generated questions (the round trip, the passage search) and keep
"from_failure": {"id", "code"}. They are never validated: a person reviews them, then adds the
ones to keep to the golden set. Unanswerable failed questions have no evidence to write from.
"""

import json
import random
from pathlib import Path

from rag_titan.evaluation.adapters.documents import DocumentSource
from rag_titan.evaluation.generate.candidates import unanswerable_candidate
from rag_titan.evaluation.generate.distractors import placed_record
from rag_titan.evaluation.generate.outputs import free_path, write_outputs
from rag_titan.evaluation.generate.passages import split_passages
from rag_titan.evaluation.generate.report_failures import draft_record, failed_in_report
from rag_titan.evaluation.generate.rewrites import code_candidate, paraphrase_candidate
from rag_titan.evaluation.generate.run_context import make_context, model_calls, waves
from rag_titan.evaluation.generate.styles import avoid_words
from rag_titan.evaluation.golden import load_golden
from rag_titan.evaluation.stages.text import tokenize


def golden_from_report(report, golden, files=None, documents=None, llm=None, verifier=None,
                       output=None, workspace=".rag_titan_eval", max_calls=None):
    """
    Write a rewrite and a near miss of every failed answerable question; return the counts.

    Args:
        report: the report of `rag-titan evaluate` (a path or the dict).
        golden: the golden file the report was made with.
        files: file or folder paths of the documents (or documents: {doc_id: text}).
        documents: instead of files: {doc_id: text}.
        llm: the writing model.
        verifier: the checking model (default: the writing model).
        output: where to write the drafts; default <golden>.from-report.json, never over a
            file that exists ("-v2", "-v3", ... instead).
        workspace: the folder of the reply cache.
        max_calls: the most real calls to each model; the run stops there.

    Returns:
        {"failed", "unknown", "skipped", "asked", "drafts", "rewrites", "near_misses",
        "stopped", "dropped", "path"}: "unknown" counts failed ids not in the golden file,
        "skipped" failed questions without placeable evidence, "dropped" is [(id, why)] of
        the drafts that failed a check; "path" is None when no draft was written.
    """
    if llm is None:
        raise ValueError("golden_from_report needs a model: llm=OllamaLLM('gemma4:latest'), "
                         "for example")
    failures = failed_in_report(_report(report))
    records = load_golden(golden)
    by_id = {record["id"]: record for record in records}
    texts = DocumentSource(files, documents).documents_for(set())
    sources = [(failure, placed) for failure in failures if failure["id"] in by_id
               for placed in [_source(by_id[failure["id"]], texts)] if placed]
    counts = {"failed": len(failures),
              "unknown": sum(failure["id"] not in by_id for failure in failures),
              "skipped": sum(failure["id"] in by_id for failure in failures) - len(sources)}
    if not sources:
        return {**counts, "asked": 0, "drafts": [], "rewrites": 0, "near_misses": 0,
                "stopped": None, "dropped": [], "path": None}
    passages = [p for name, text in sorted(texts.items()) for p in split_passages(name, text)]
    context = make_context(llm, verifier, passages, workspace, max_calls, keep_parametric=False)
    candidates = []
    stopped = waves(sources, lambda item: _pair(item, context), 1, lambda item: True,
                    candidates.extend)
    counts.update(asked=len(candidates) // 2, stopped=stopped)
    return _written(candidates, by_id, counts, (golden, output, model_calls(context)))

def _written(candidates, by_id, counts, where):
    """
    Write the drafts (when there are any) and return the run's result.

    Args:
        candidates: every rewrite and near-miss candidate of the run.
        by_id: {id: golden question}.
        counts: the run's counts so far.
        where: (the golden file, the output path or None, the model calls).
    """
    golden, output, calls = where
    drafts, path = _drafts(candidates, by_id), None
    counts["dropped"] = [(c["from_failure"]["id"], c["dropped_because"]) for c in candidates
                         if c["decision"] not in ("accept", "review")]
    if drafts:              # an empty file is no golden set: the reasons are in "dropped"
        path = free_path(output or Path(golden).with_name(f"{Path(golden).stem}"
                                                          ".from-report.json"))
        write_outputs(path, drafts, candidates, {**counts, "written": len(drafts),
                                                 "calls": calls})
    return {**counts, "drafts": drafts,
            "rewrites": sum(d.get("answerable") is not False for d in drafts),
            "near_misses": sum(d.get("answerable") is False for d in drafts),
            "path": str(path) if path else None}


def _report(report):
    """The report dict, from a path or the dict itself."""
    if isinstance(report, dict):
        return report
    path = Path(report)
    if not path.is_file():
        raise FileNotFoundError(f"Report not found: {path}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"{path} is not valid JSON: {error.msg}")


def _source(record, texts):
    """
    The failed question ready for the generator's steps, or None when it cannot be used:
    unanswerable, without an answer, or with evidence that is not in the documents.

    Args:
        record: the golden question.
        texts: {doc_id: text} of the documents.
    """
    if record.get("answerable") is False or not record.get("expected_answer") \
            or not record.get("expected_evidence"):
        return None
    placed = placed_record(record, texts)
    if placed is None:
        return None
    return {**placed, "provenance": dict(record.get("provenance") or {}),
            "task_type": record.get("task_type")}


def _pair(item, context):
    """The rewrite and the near-miss candidates of one failed question, tagged with it."""
    failure, source = item
    pair = [_rewrite(source, context), unanswerable_candidate(source, context)]
    for candidate in pair:
        candidate["from_failure"] = failure
        candidate.setdefault("requested_style", None)
    return pair


def _rewrite(source, context):
    """
    A paraphrase; for a question that shares no word with its evidence (already reworded,
    nothing to paraphrase), the keyword rewrite of code instead, unless it is keyword style.

    Args:
        source: the failed question, with placed evidence.
        context: the run context.
    """
    quotes = [item["quote"] for item in source["expected_evidence"]]
    if avoid_words(source["question"], quotes) or source.get("style") == "keyword":
        return paraphrase_candidate(source, context)
    return code_candidate(source, "keyword", context, random.Random(source["id"]))


def _drafts(candidates, by_id):
    """
    The kept candidates as draft records with free ids, in the order they were written. A
    draft worded like a golden question (or an earlier draft) is dropped as a duplicate.

    Args:
        candidates: the run's candidates; a duplicate is marked dropped in place.
        by_id: {id: golden question}.
    """
    taken, drafts = set(by_id), []
    wordings = {_wording(record["question"]): record["id"] for record in by_id.values()}
    for candidate in candidates:
        if candidate["decision"] not in ("accept", "review"):
            continue
        same = wordings.get(_wording(candidate["record"]["question"]))
        if same:
            candidate.update(decision="drop",
                             dropped_because=f"duplicate: {same} has the same wording")
            continue
        original = by_id[candidate["from_failure"]["id"]]
        kind = "near-miss" if candidate["requested_type"] == "unanswerable" else "rewrite"
        record = draft_record(candidate, original, kind, taken)
        taken.add(record["id"])
        wordings[_wording(record["question"])] = record["id"]
        drafts.append(record)
    return drafts


def _wording(question):
    """A question's words, to find the same question written again."""
    return " ".join(tokenize(question))
