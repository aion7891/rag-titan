"""
Suggest answer keys: other wordings of each required fact, and claims only a wrong answer makes.

    from rag_titan.evaluation.generate.suggest import suggest_keys
    from rag_titan.llm import OllamaLLM

    result = suggest_keys("golden.json", llm=OllamaLLM("gemma4:latest"))
    result["suggested"]         # how many questions got suggestions

The model only suggests. Code checks each suggestion (suggest_checks.py) and keeps it under the
record's "suggested" key, which no metric reads, until a person accepts it with
`rag-titan golden review`: then it becomes "fact_variants" and "forbidden_claims". The file is
saved after every question, and replies are cached in workspace/cache.sqlite, so a stopped run
goes on where it stopped.
"""

from pathlib import Path

from rag_titan.evaluation.generate.review_files import load_records, save_records
from rag_titan.evaluation.generate.suggest_checks import MAX_EACH, checked_suggestion
from rag_titan.evaluation.judge.models import model_id
from rag_titan.evaluation.runtime import (
    BudgetExhausted,
    CachedLLM,
    ModelReplyError,
    ModelUnavailable,
    ask_json,
)

SUGGEST = {"version": "suggest-1", "text": f"""\
You help write the answer key of a test question for a question-answering system.

You get a question, its right answer, its required facts (short phrases a right answer must
contain) and the evidence the answer comes from. Reply with one JSON object:
  "variants": {{required fact: [other ways a right answer may write that same fact]}},
  "forbidden_claims": [short phrases that only a WRONG answer would contain].

Rules:
- A variant means exactly the same as its fact: "24 hours" -> "one day", "twenty-four
  hours". Never change a number or an amount. At most {MAX_EACH} per fact; [] when none.
- A forbidden claim is a likely mistake: a wrong number, the opposite rule, a permission that
  does not exist. It must contradict the evidence and never appear in the right answer. Write
  the few words a wrong answer would use ("48 hours", "no approval needed"). At most
  {MAX_EACH}.
- Use only the facts you are given. Code checks every suggestion, and a person approves it.

Example question: "How many books can one library card borrow?"
Right answer: "Up to 12 books per card." Required facts: ["12 books"]
Example reply: {{"variants": {{"12 books": ["twelve books"]}},
"forbidden_claims": ["unlimited books", "10 books"]}}
"""}


def suggest_keys(golden, llm, workspace=".rag_titan_eval", max_calls=None, ids=None,
                 force=False):
    """
    Ask the model for answer keys of each question that has none yet; return the counts.

    Args:
        golden: the golden JSON file; it is updated after each question.
        llm: the model that suggests (any rag-titan chat model).
        workspace: the folder of the reply cache; None keeps it in memory.
        max_calls: the most real model calls; the run stops there and goes on next time.
        ids: only these question ids; default every answerable question.
        force: ask again for questions that already have suggestions or answer keys.

    Returns:
        {"asked", "suggested", "nothing", "unusable", "stopped", "path"}: "stopped" is False,
        or why the run stopped before the end (run it again to go on).
    """
    records = load_records(golden)
    chosen = chosen_records(records, ids, force)
    model = cached_model(llm, workspace, max_calls)
    counts = {"asked": 0, "suggested": 0, "nothing": 0, "unusable": 0, "stopped": False}
    for record in chosen:
        try:
            reply = ask_json(model, SUGGEST["text"], suggest_message(record),
                             required_keys=("variants", "forbidden_claims"))
        except BudgetExhausted:
            counts["stopped"] = "the limit of model calls (max_calls) was reached"
            break
        except ModelUnavailable as error:
            counts["stopped"] = str(error)
            break
        except ModelReplyError:
            counts["asked"] += 1
            counts["unusable"] += 1
            continue
        counts["asked"] += 1
        suggestion = checked_suggestion(record, reply)
        record.pop("suggested", None)
        if suggestion:
            record["suggested"] = {**suggestion, "model": model.model,
                                   "prompt": SUGGEST["version"]}
        counts["suggested" if suggestion else "nothing"] += 1
        save_records(golden, records)
    return {**counts, "path": str(golden)}


def chosen_records(records, ids, force):
    """
    The answerable questions to ask about, in file order.

    Args:
        records: the golden questions.
        ids: only these ids, or None; an unknown id is an error.
        force: also the questions that have suggestions or answer keys already.
    """
    if ids is not None:
        unknown = sorted(set(ids) - {record["id"] for record in records})
        if unknown:
            raise ValueError(f"No question with the id {', '.join(map(repr, unknown))}")
    keys = ("suggested", "fact_variants", "forbidden_claims")
    return [record for record in records
            if record.get("answerable") is not False and record.get("expected_answer")
            and (ids is None or record["id"] in ids)
            and (force or not any(key in record for key in keys))]


def suggest_message(record):
    """What the model reads: the question, its answer, facts and evidence quotes."""
    quotes = [item if isinstance(item, str) else item.get("quote")
              for item in record.get("expected_evidence") or []]
    lines = [f"Question: {record['question']}", f"Right answer: {record['expected_answer']}",
             f"Required facts: {record.get('required_facts') or []}"]
    lines += [f"Evidence: {quote}" for quote in quotes if isinstance(quote, str)]
    return "\n".join(lines)


def cached_model(llm, workspace, max_calls):
    """
    The model with the reply cache of the workspace, known by its model id.

    Args:
        llm: any rag-titan chat model.
        workspace: the folder of cache.sqlite; None keeps the cache in memory.
        max_calls: the most real model calls, or None.
    """
    path = None
    if workspace:
        Path(workspace).mkdir(parents=True, exist_ok=True)
        path = Path(workspace) / "cache.sqlite"
    model = CachedLLM(llm, path, max_calls=max_calls)
    model.model = model_id(llm)          # an updated local model is asked again
    return model
