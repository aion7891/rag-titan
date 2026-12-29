"""
The inputs of a golden judge run: the documents, the models of the roles, `only`, warnings.

    raw, ids = check_roles(judge, reviewer, adjudicator)   # ids: {"judge": "gemma4:latest@eb21..."}
    models = cached_models(raw, ids, ".rag_titan_eval", max_calls=500)
"""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from rag_titan.evaluation.adapters.documents import DocumentSource
from rag_titan.evaluation.judge.models import model_id, steady
from rag_titan.evaluation.runtime import BudgetExhausted, CachedLLM, ModelUnavailable

ONLY = ("pass", "fix", "unsure", "new")


def check_roles(judge, reviewer, adjudicator):
    """({role: model}, {role: model id}) after checking that it is a real review."""
    if judge is None or reviewer is None:
        raise ValueError("The golden judge needs a judge and a reviewer, two different models: "
                         "one judge alone is not a review. For example judge=OllamaLLM("
                         "'gemma4:latest'), reviewer=OllamaLLM('gemma3:4b')")
    given = {"judge": judge, "reviewer": reviewer, "adjudicator": adjudicator or judge}
    copies = {id(llm): steady(llm) for llm in given.values()}   # one per model, as given
    raw = {role: copies[id(llm)] for role, llm in given.items()}
    known, ids = {}, {}
    for role, llm in raw.items():
        if id(llm) not in known:
            known[id(llm)] = model_id(llm)       # asks Ollama once per model
        ids[role] = known[id(llm)]
    if ids["judge"] == ids["reviewer"]:
        raise ValueError(f"The reviewer must be another model than the judge ({ids['judge']}): "
                         "a model only agrees with itself")
    return raw, ids


def cached_models(raw, ids, workspace, max_calls):
    """{role: CachedLLM}: one per model, known in the cache by its model id."""
    path = None
    if workspace:
        Path(workspace).mkdir(parents=True, exist_ok=True)
        path = Path(workspace) / "cache.sqlite"
    wrapped, models = {}, {}
    for role, llm in raw.items():
        if id(llm) not in wrapped:
            wrapped[id(llm)] = CachedLLM(llm, path, max_calls=max_calls)
            wrapped[id(llm)].model = ids[role]       # an updated local model is asked again
        models[role] = wrapped[id(llm)]
    return models


def judge_texts(files, documents):
    """{doc_id: text} of the documents the records quote."""
    if files is None and documents is None:
        raise ValueError("The golden judge reads the documents the records quote: give "
                         "files= (or --files) or documents=")
    if callable(documents):
        raise ValueError("The golden judge reads the whole documents: give files= or a dict")
    return DocumentSource(files, documents).documents_for(set())


def parse_only(only):
    """The set of last verdicts to judge again, or None for all."""
    if only is None:
        return None
    chosen = {part.strip() for part in only.split(",")} if isinstance(only, str) else set(only)
    wrong = sorted(str(part) for part in chosen - set(ONLY))
    if wrong or not chosen:
        raise ValueError(f"only takes {', '.join(ONLY)} (comma separated), got "
                         f"{', '.join(wrong) or 'nothing'}")
    return chosen


def writer_warnings(records, raw):
    """A warning for each judge model that also wrote records of the set."""
    writers = {}
    for record in records:
        provenance = record.get("provenance") if isinstance(record.get("provenance"), dict) \
            else {}
        writer = provenance.get("generator")
        writers[writer] = writers.get(writer, 0) + 1
    found = {}
    for role, llm in raw.items():
        if writers.get(llm.model) and llm.model not in found:
            found[llm.model] = (f"the {role} {llm.model} also wrote {writers[llm.model]} of "
                                "these records: a model is kind to its own work; another "
                                "model checks better")
    return list(found.values())


def brief_file(brief):
    """The brief's path for golden.judge.json (None for a brief given as text)."""
    if isinstance(brief, str) and "\n" not in brief and Path(brief).is_file():
        return brief
    return None


def each_record(work, items, workers):
    """
    (results in order, None), or (the results before a stop, why it stopped): a run out of
    calls, or a model that cannot answer, stops cleanly and keeps what is done.

    Args:
        work: the function to run on each item.
        items: the items.
        workers: items at the same time (threads).
    """
    done = []
    try:
        if workers <= 1:
            for item in items:
                done.append(work(item))
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                for result in pool.map(work, items):
                    done.append(result)
    except (BudgetExhausted, ModelUnavailable) as error:
        return done, str(error)
    return done, None
