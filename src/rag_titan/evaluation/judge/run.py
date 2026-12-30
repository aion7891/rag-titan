"""
judge_golden: the golden judge on a whole golden set.

    from rag_titan.evaluation.judge import judge_golden
    from rag_titan.llm import OllamaLLM

    result = judge_golden("golden.json", files=["docs/"], judge=OllamaLLM("gemma4:latest"),
                          reviewer=OllamaLLM("gemma3:4b"))
    result["summary"]["status"]          # {"pass": 40, "fix": 8, "unsure": 2}

It checks the golden records only, never your RAG's answers. One model at a time (an Ollama
server keeps one loaded): judge A labels every record, then judge B, then the panel decides
each one, asking only the adjudicator (A's and B's replies come from the cache). Replies are
cached in workspace/cache.sqlite; a record whose verdict key is unchanged is not judged again.
"""

from pathlib import Path

from rag_titan.evaluation.brief import load_brief
from rag_titan.evaluation.generate.passages import split_passages
from rag_titan.evaluation.generate.review_files import load_records
from rag_titan.evaluation.golden import load_golden
from rag_titan.evaluation.judge.clarity import add_clarity
from rag_titan.evaluation.judge.inputs import (
    brief_file,
    cached_models,
    check_roles,
    each_record,
    judge_texts,
    parse_only,
    writer_warnings,
)
from rag_titan.evaluation.judge.labels import ask_labels
from rag_titan.evaluation.judge.models import ROLES, cloud_notice
from rag_titan.evaluation.judge.panel import judge_record
from rag_titan.evaluation.judge.results import (
    current_block,
    entry_of,
    load_verdicts,
    save_judged,
    verdict_key,
)
from rag_titan.evaluation.judge.rules import code_checks
from rag_titan.evaluation.judge.summary import summarize, summary_lines
from rag_titan.evaluation.judge.view import judge_view, render_view
from rag_titan.evaluation.verify.index import PassageIndex


def judge_golden(golden, files=None, documents=None, judge=None, reviewer=None,
                 adjudicator=None, brief=None, workspace=".rag_titan_eval", workers=1,
                 max_calls=None, only=None, show=True):
    """
    Judge every golden record; write the verdicts into the set and golden.judge.json.

    Args:
        golden: a golden JSON file (updated, golden.original.json kept), or a list of records
            (nothing is written).
        files: file or folder paths of the documents the records quote.
        documents: instead of files: {doc_id: text}.
        judge: judge A, any rag-titan chat model.
        reviewer: judge B, another model (another family is the best check).
        adjudicator: decides what A and B disagree on; default the judge.
        brief: a brief file or text (rag-titan golden brief writes one), or None.
        workspace: folder of the reply cache; None keeps the replies in memory.
        workers: records judged at the same time.
        max_calls: the most real calls to each model.
        only: judge only records whose last verdict is one of these: "pass", "fix",
            "unsure", "new" (never judged); a list or "fix,unsure". None judges all.
        show: print the cloud notice and the summary.

    Returns:
        {"records", "summary", "path" (or None), "verdicts" (golden.judge.json or None)}.
    """
    path = None if isinstance(golden, list) else Path(golden)
    records = load_records(path) if path else load_golden(golden)
    texts, loaded, chosen = judge_texts(files, documents), load_brief(brief), parse_only(only)
    raw, ids = check_roles(judge, reviewer, adjudicator)
    work, entries, todo, index = _plan(path, records, (texts, loaded), ids, chosen)
    notice = cloud_notice(raw, len(todo))
    if show and notice:
        print(notice)
    verdicts, stopped, calls = _ask(todo, (raw, ids), (texts, index, loaded),
                                    (workspace, max_calls, workers))
    for item, verdict in zip(todo, verdicts):
        entries[item["id"]] = entry_of(verdict, item["key"])
    keys = {item["id"]: item["key"] for item in work}
    records = [current_block(record, entries.get(record["id"]), keys, ids, loaded)
               for record in records]
    run = {"judged": [verdict["id"] for verdict in verdicts], "models": ids, "calls": calls,
           "warnings": writer_warnings(records, raw), "stopped": stopped}
    summary = summarize(entries, run)
    target = save_judged(path, records, entries, {**run, "summary": summary, "brief": loaded,
                                             "brief_file": brief_file(brief), "files": files})
    if show:
        print("\n".join(summary_lines(summary, path)))
    return {"records": records, "summary": summary, "path": str(path) if path else None,
            "verdicts": str(target) if target else None}


def _plan(path, records, inputs, ids, chosen):
    """
    (every record prepared, the verdicts kept from the last run, the records to judge now,
    the passage index).

    Args:
        path: the golden file, or None for a list.
        records: the golden records.
        inputs: (texts, the loaded brief).
        ids: {role: model id}.
        chosen: the `only` set, or None.
    """
    texts, brief = inputs
    previous = ((load_verdicts(path) or {}).get("records") or {}) if path else {}
    index = PassageIndex([p for name, text in sorted(texts.items())
                          for p in split_passages(name, text)])
    work = [prepare_record(record, texts, index, brief, ids) for record in records]
    entries = {item["id"]: previous[item["id"]] for item in work if item["id"] in previous}
    todo = [item for item in work if _wanted(item, chosen, previous)]
    return work, entries, todo, index


def _ask(todo, roles, context, options):
    """
    (verdicts, why it stopped or None, {model id: calls}) of the records to judge.

    Args:
        todo: the prepared records to judge.
        roles: ({role: model}, {role: model id}).
        context: (texts, index, brief).
        options: (workspace, max_calls, workers).
    """
    (raw, ids), (workspace, max_calls, workers) = roles, options
    models = cached_models(raw, ids, workspace, max_calls)
    try:
        verdicts, stopped = _judge(todo, models, context, workers)
        return verdicts, stopped, {ids[role]: models[role].stats() for role in ROLES}
    finally:
        for llm in {id(llm): llm for llm in models.values()}.values():
            llm.close()


def prepare_record(record, texts, index, brief, ids):
    """
    What a record's verdict depends on: {"id", "record", "view", "key"}.

    Args:
        record: the golden record.
        texts: {doc_id: text}.
        index: the PassageIndex of the texts.
        brief: the loaded brief, or None.
        ids: {role: model id}.
    """
    code = code_checks(record, texts, brief)
    view = judge_view(record, code, index, brief)
    return {"id": record["id"], "record": record, "view": view,
            "key": verdict_key(record, render_view(view), code, brief, ids)}


def _wanted(item, chosen, previous):
    """True when the record must be judged now: chosen by only, and its key changed."""
    entry = previous.get(item["id"])
    validation = item["record"].get("validation")
    judged = validation.get("judge") if isinstance(validation, dict) else None
    status = judged.get("status") if isinstance(judged, dict) else "new"
    if chosen is not None and status not in chosen:
        return False
    return entry is None or entry.get("key") != item["key"]


def _judge(todo, models, context, workers):
    """
    Judge A on every record, then judge B, then the panel; return (verdicts, stopped).

    Args:
        todo: the prepared records to judge.
        models: {role: CachedLLM}.
        context: (texts, index, brief).
        workers: records at the same time.
    """
    texts, index, brief = context
    for role in ("judge", "reviewer"):
        _, stopped = each_record(lambda item: add_clarity(
            models[role], item["view"], ask_labels(models[role], item["view"])), todo, workers)
        if stopped:
            return [], stopped
    return each_record(lambda item: judge_record(item["record"], texts, index, models, brief),
                 todo, workers)
