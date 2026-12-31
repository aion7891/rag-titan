"""
Your own questions, with their evidence found and checked by the models.

    result = golden_from_questions(["How many leave days do I get?"], files=["docs/"],
                                   llm=OllamaLLM("gemma3:4b"), verifier=OllamaLLM("qwen3:4b"))

Real questions (from users, support tickets, query logs) are better than invented ones. For
each, the best passages are searched (BM25), the model points to the passage and quotes the
words that answer it, code checks the quote, and the record goes through the same round trip
as generated ones. Your question is never reworded and never dropped: one that fails a check is
kept for review, with a note that says what to look at. A question no passage answers is kept
for review as "unanswerable": a person should confirm the documents really do not cover it.
"""

from rag_titan.evaluation.adapters.documents import DocumentSource
from rag_titan.evaluation.adapters.placement import locate
from rag_titan.evaluation.generate.checks import LEAKS, answer_facts, question_problems
from rag_titan.evaluation.generate.outputs import free_path, write_outputs
from rag_titan.evaluation.generate.passages import split_passages
from rag_titan.evaluation.generate.prompts import EVIDENCE
from rag_titan.evaluation.generate.run_context import make_context, model_calls, waves
from rag_titan.evaluation.golden_sizes import with_size
from rag_titan.evaluation.runtime import ModelReplyError, ask_json
from rag_titan.evaluation.verify.cascade import verify_question

TOP_K = 5
KEYS = ["passage", "quote", "answer", "required_facts"]


def golden_from_questions(questions, files=None, documents=None, llm=None, verifier=None,
                          output="golden.json", workspace=".rag_titan_eval", max_calls=None,
                          show=True):
    """
    Find and check the evidence of your questions; return {"questions", "review", "summary",
    "path"}. Questions answered without documents are kept (they are yours), tagged parametric.
    The call limit or a model that cannot answer stops the run: the questions done are written.
    """
    if llm is None:
        raise ValueError("golden_from_questions needs a model: llm=OllamaLLM('gemma3:4b'), "
                         "for example")
    if not isinstance(questions, list) or not questions or \
            not all(isinstance(q, str) and q.strip() for q in questions):
        raise ValueError("questions must be a non-empty list of texts")
    texts = DocumentSource(files, documents).documents_for(set())
    passages = [p for name, text in sorted(texts.items()) for p in split_passages(name, text)]
    context = make_context(llm, verifier, passages, workspace, max_calls, keep_parametric=True)
    candidates = []          # the call limit or a failed model stops the run; the rest is kept
    stopped = waves(list(enumerate(questions, start=1)),
                    lambda item: _candidate(item[1].strip(), item[0], context), 1,
                    lambda item: True, candidates.append)
    kept = [c for c in candidates if c["decision"] in ("accept", "review")]
    for candidate in kept:                    # short, long or crossing evidence, by code
        candidate["record"] = with_size(candidate["record"], texts)
    records = [dict(c["record"], decision=c["decision"], **({"note": c["note"]} if c.get("note")
                                                            else {})) for c in kept]
    counts = {d: sum(c["decision"] == d for c in candidates) for d in ("accept", "review", "drop")}
    quality = {"questions": len(questions), "done": len(candidates), **counts,
               "calls": model_calls(context), "stopped": stopped}
    path, _, _ = write_outputs(free_path(output), records, candidates, quality)
    notes = [f"  {c['record']['id']} review: {c['note']}" for c in kept if c.get("note")]
    stop = [f"  stopped early after {len(candidates)} of {len(questions)}: {stopped}"] \
        if stopped else []
    summary = "\n".join([f"{len(questions)} questions: accepted {counts['accept']} · waiting for "
                         f"review {counts['review']}", *notes, *stop, f"Written: {path}"])
    if show:
        print(summary)
    return {"questions": [c["record"] for c in candidates if c["decision"] == "accept"],
            "review": [c["record"] for c in candidates if c["decision"] == "review"],
            "summary": summary, "path": str(path)}


def _candidate(question, number, context):
    """Find, check and verify the evidence of one question; anything but accept is review."""
    draft = {"id": f"q-{number:04d}", "question": question, "validated": False,
             "provenance": dict(context["provenance"])}
    hits = [passage for passage, _ in context["index"].search(question, TOP_K)]
    try:
        found = _evidence(question, hits, context["generator"]) if hits else None
    except (ModelReplyError, ValueError) as error:
        return _review(draft, f"evidence: {error}; write the answer and the evidence yourself")
    if found is None:
        return _review({**draft, "answerable": False, "task_type": "unanswerable"},
                       "no passage answers it: check it is not in the documents")
    reply, fact = found
    record = {**draft, "expected_answer": reply["expected_answer"],
              "required_facts": answer_facts(reply["required_facts"], question),
              "expected_evidence": [fact], "answerable": True, "task_type": "fact"}
    problems = question_problems({**reply, "question": question}, [fact["quote"]])
    # your question may name its source or be short; the model's answer may not leak
    problems = [p for p in problems if not p.startswith(("the question", "it refers"))]
    problems += [f'the answer refers to its source ("{phrase}")' for phrase in LEAKS
                 if phrase in reply["expected_answer"].lower()][:1]
    if problems:
        return _review(record, f"code checks: {problems[0]}")
    result = verify_question(record, context["verifier"], context["index"],
                             context["same_model"], keep_parametric=True)
    if result["decision"] == "drop":
        return _review(result["record"], f"{result['dropped_because']}: check the answer and "
                                         "its required facts")
    return {key: result[key] for key in ("record", "decision", "dropped_because", "tags", "note")}


def _review(record, note):
    """A question kept for a person to check, with what to look at."""
    return {"record": record, "decision": "review", "dropped_because": None, "note": note}


def _evidence(question, hits, generator):
    """
    Return (the reply with "expected_answer", the checked evidence span), or None when the model
    says no passage answers. A quote that is not in its passage raises a ValueError.
    """
    listing = "\n\n".join(f"[{n}] {p['text']}" for n, p in enumerate(hits, start=1))
    reply = ask_json(generator, EVIDENCE["text"], f"Question: {question}\n\n{listing}", KEYS)
    number = reply["passage"]
    if not isinstance(number, int) or isinstance(number, bool) or not 1 <= number <= len(hits):
        return None
    passage = hits[number - 1]
    span = locate(str(reply["quote"]).strip(), passage["text"]) if reply["quote"] else None
    if span is None:
        raise ValueError(f"the quote is not in passage {number}")
    start, end = span
    fact = {"doc_id": passage["doc_id"], "start": passage["start"] + start,
            "end": passage["start"] + end, "quote": passage["text"][start:end]}
    facts = [str(item) for item in reply["required_facts"]] \
        if isinstance(reply["required_facts"], list) else []
    return {"expected_answer": str(reply["answer"]), "required_facts": facts}, fact
