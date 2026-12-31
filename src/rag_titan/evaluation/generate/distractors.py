"""
Distractors on purpose: passages that look like the answer but do not give it.

    from rag_titan.evaluation.generate.distractors import find_distractors
    from rag_titan.llm import OllamaLLM

    result = find_distractors("golden.json", documents, llm=OllamaLLM("gemma4:latest"))
    result["found"]           # how many questions got distractors

For each answerable question, keyword search (BM25) finds the passages closest to it that do
not hold its evidence, and the checking model sorts them (check 4 of the generator,
verify/alternatives.py): which answer the question, which are only on its topic. Only the
passages confirmed NOT to answer are kept, as "related_evidence", at most 3 (the closest).
Passages that answer are counted, never saved: check those questions in `golden review`.

Scoring then asks: did retrieval (and the reranker) put the gold chunk above every distractor?
That is "gold_above_distractors" (stages/answer_ways.py). The file is saved after every
question and replies are cached, so a stopped run goes on where it stopped.
"""

from rag_titan.evaluation.generate.passages import split_passages
from rag_titan.evaluation.generate.review_files import load_records, save_records
from rag_titan.evaluation.generate.suggest import cached_model
from rag_titan.evaluation.runtime import BudgetExhausted, ModelUnavailable
from rag_titan.evaluation.stages.spans import evidence_spans
from rag_titan.evaluation.verify.alternatives import find_alternatives
from rag_titan.evaluation.verify.index import PassageIndex
from rag_titan.evaluation.verify.prompts import ALTERNATIVES

MAX_DISTRACTORS = 3
# about one paragraph: with the generator's 200-word passages, the closest look-alike (the
# next section of the same page) was inside the question's own passage and never shown
PASSAGE_WORDS = 60
CHECKED_KEY = "distractor_check"     # {"model", "prompt"}: asked already, no need again


def find_distractors(golden, documents, llm, workspace=".rag_titan_eval", max_calls=None,
                     ids=None, force=False):
    """
    Add distractors to each answerable question not checked yet; return the counts.

    Args:
        golden: the golden JSON file; it is updated after each question.
        documents: {doc_id: text} of the documents the questions quote.
        llm: the checking model (any rag-titan chat model).
        workspace: the folder of the reply cache; None keeps it in memory.
        max_calls: the most real model calls; the run stops there and goes on next time.
        ids: only these question ids; default every answerable question.
        force: ask again for questions that were checked already.

    Returns:
        {"asked", "found", "nothing", "unusable", "answering", "unplaced", "stopped",
        "path"}: "answering" counts passages that also answer (not saved), "unplaced" the
        questions whose evidence is not in the documents; "stopped" is False, or why the run
        stopped before the end.
    """
    if not isinstance(documents, dict) or not documents:
        raise ValueError("documents must be a non-empty {doc_id: text} dict")
    records = load_records(golden)
    index = PassageIndex([passage for name, text in sorted(documents.items())
                          for passage in split_passages(name, text, PASSAGE_WORDS)])
    model = cached_model(llm, workspace, max_calls)
    counts = {"asked": 0, "found": 0, "nothing": 0, "unusable": 0, "answering": 0,
              "unplaced": 0, "stopped": False}
    for record in distractor_records(records, ids, force):
        placed = placed_record(record, documents)
        if placed is None:
            counts["unplaced"] += 1
            continue
        try:
            found = find_alternatives(model, placed, index)
        except BudgetExhausted:
            counts["stopped"] = "the limit of model calls (max_calls) was reached"
            break
        except ModelUnavailable as error:
            counts["stopped"] = str(error)
            break
        counts["asked"] += 1
        _keep((record, placed), found, counts, model.model)
        save_records(golden, records)
    return {**counts, "path": str(golden)}


def _keep(records, found, counts, model):
    """
    Add the confirmed distractors of one question to it and count what happened.

    Args:
        records: (the golden question, changed in place; its copy with placed evidence).
        found: find_alternatives()'s result.
        counts: the run's counts, changed in place.
        model: the checking model's id, kept with the record.
    """
    record, placed = records
    if not found["checked"]:
        counts["unusable"] += 1
        return
    counts["answering"] += len(found["alternative_evidence"]) + len(found["conflicts"])
    new = new_spans(placed, found["related_evidence"])[:MAX_DISTRACTORS]
    if new:
        record["related_evidence"] = [*(record.get("related_evidence") or []), *new]
    record[CHECKED_KEY] = {"model": model, "prompt": ALTERNATIVES["version"]}
    counts["found" if new else "nothing"] += 1


def distractor_records(records, ids, force):
    """
    The answerable questions with evidence to find distractors for, in file order.

    Args:
        records: the golden questions.
        ids: only these ids, or None; an unknown id is an error.
        force: also the questions that were checked already.
    """
    if ids is not None:
        unknown = sorted(set(ids) - {record["id"] for record in records})
        if unknown:
            raise ValueError(f"No question with the id {', '.join(map(repr, unknown))}")
    return [record for record in records
            if record.get("answerable") is not False and record.get("expected_answer")
            and record.get("expected_evidence") and (ids is None or record["id"] in ids)
            and (force or CHECKED_KEY not in record)]


def placed_record(record, documents):
    """
    A copy of the record whose evidence is exact spans with their quotes, or None when the
    evidence cannot be placed in the documents (a quote that is not there, or twice).

    Args:
        record: a golden question with expected_evidence (quotes or spans).
        documents: {doc_id: text}.
    """
    try:
        spans = evidence_spans(record["expected_evidence"], documents)
    except ValueError:
        return None
    evidence = [{"doc_id": doc_id, "start": start, "end": end,
                 "quote": documents[doc_id][start:end]} for doc_id, start, end in spans]
    return {**record, "expected_evidence": evidence}


def new_spans(record, spans):
    """
    The spans that overlap none of the record's evidence, alternatives or distractors, each
    once, in order.

    Args:
        record: the golden question.
        spans: {"doc_id", "start", "end"} spans of candidate distractors.
    """
    taken = [item for key in ("expected_evidence", "alternative_evidence", "related_evidence")
             for item in record.get(key) or [] if isinstance(item, dict)]
    kept = []
    for span in spans:
        if not any(_overlap(span, other) for other in taken + kept):
            kept.append({key: span[key] for key in ("doc_id", "start", "end")})
    return kept


def _overlap(one, other):
    """True when two spans share a character of the same document."""
    return (one["doc_id"] == other.get("doc_id") and isinstance(other.get("start"), int)
            and one["start"] < other["end"] and one["end"] > other["start"])
