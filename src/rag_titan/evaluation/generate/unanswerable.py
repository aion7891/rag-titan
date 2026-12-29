"""
Questions the documents cannot answer, made by a near miss, and checked by search.

    question, problems = near_miss(llm, record)
    check = verify_unanswerable(verifier, question, index)

A near miss takes an accepted question and changes one detail into a similar one the documents
do not cover ("meal allowance" -> "laundry allowance"): it sounds like it belongs, which is what
makes it a good test of whether a system admits it does not know. Then it is checked: the best
passages for it are shown to the verifier, and any passage that answers it drops the question.
So does a confident answer without documents, because a pipeline's model would give it too.
"""

from rag_titan.evaluation.generate.checks import question_text_problems
from rag_titan.evaluation.generate.prompts import OUT_OF_SCOPE
from rag_titan.evaluation.runtime import ModelReplyError, ask_json
from rag_titan.evaluation.stages.text import tokenize
from rag_titan.evaluation.verify.answers import closed_book
from rag_titan.evaluation.verify.confidence import ACCEPT_AT, REVIEW_AT, SAME_MODEL, decide
from rag_titan.evaluation.verify.prompts import ANSWERS, ANSWERS_REMINDER, NEAR_MISS

TOP_K = 20


def near_miss(llm, record, guidance=""):
    """
    Return (a near-miss question, problems): problems is [] when the question can be used.
    guidance is the brief's block for this prompt ("" without one).

    Raises:
        ModelReplyError: when the model gave no usable JSON object.
    """
    evidence = "\n".join(f"- {item['quote']}" for item in record["expected_evidence"])
    reply = ask_json(llm, NEAR_MISS["text"] + guidance,
                     f"Question: {record['question']}\nEvidence:\n{evidence}", ["question"])
    question = reply["question"] if isinstance(reply["question"], str) else ""
    problems = question_text_problems(question)
    # Compared word by word: a changed product code ("V2" -> "V1") is a real near miss, though
    # the two texts are 98% the same; the passages check then drops one that is still answered.
    if tokenize(question) == tokenize(record["question"]):
        problems.append("the question was not changed")
    return question.strip(), problems


def out_of_scope_question(llm, topic, guidance=""):
    """
    Return (a question about a topic the brief says the documents do not cover, problems).

    Args:
        llm: the writing model.
        topic: one item of the brief's Out of scope ("salary and bonuses").
        guidance: the brief's block for this prompt.

    Raises:
        ModelReplyError: when the model gave no usable JSON object.
    """
    reply = ask_json(llm, OUT_OF_SCOPE["text"] + guidance, f"Topic: {topic}", ["question"])
    question = reply["question"] if isinstance(reply["question"], str) else ""
    return question.strip(), question_text_problems(question)


def verify_unanswerable(verifier, question, index, top_k=TOP_K):
    """
    Return {"answered_by": [passage ids that answer it], "declined": True when the verifier
    said it does not know without documents, "closed_book": its answer}.

    Raises:
        ModelReplyError: when the verifier gives no usable {"answers": [...]} object.
    """
    hits = [passage for passage, _ in index.search(question, top_k)]
    answered_by = []
    if hits:
        listing = "\n\n".join(f"[{number}] {passage['text']}"
                              for number, passage in enumerate(hits, start=1))
        reply = ask_json(verifier, ANSWERS["text"],
                         f"Question: {question}\n\n{listing}\n\n{ANSWERS_REMINDER}", ["answers"])
        numbers = reply["answers"]
        if not isinstance(numbers, list):        # "answers": "none" must not pass as no answer
            raise ModelReplyError(f'"answers" must be a list, got {numbers!r}', str(reply))
        numbers = [int(n) if isinstance(n, str) and n.strip().isdigit() else n for n in numbers]
        answered_by = [hits[n - 1]["id"] for n in numbers
                       if isinstance(n, int) and not isinstance(n, bool) and 1 <= n <= len(hits)]
    book = closed_book(verifier, {"question": question})
    return {"answered_by": answered_by, "declined": book["declined"],
            "closed_book": book["answer"]}


def unanswerable_decision(check, same_model, accept_at=ACCEPT_AT, review_at=REVIEW_AT):
    """
    Return (decision, confidence, why dropped or None) for a checked near miss.

    A passage that answers it, or an answer without documents, drops it (the design's rule:
    a pipeline's model would answer it from memory too).
    """
    if check["answered_by"]:
        return "drop", 0.0, f"a passage answers it: {check['answered_by'][0]}"
    if not check["declined"]:
        return "drop", 0.0, "answered without the documents"
    value = SAME_MODEL if same_model else 1.0
    return decide(value, accept_at, review_at), value, None


def unanswerable_record(record_id, question, source, provenance, topic=None):
    """
    The golden record of a checked unanswerable question: answerable false, no evidence.

    Args:
        record_id: its id, or None until the questions are numbered.
        question: the question.
        source: the accepted record a near miss was made from (None for an out-of-scope one).
        provenance: the run's provenance.
        topic: the brief's Out of scope item it asks about, if any.
    """
    origin = {"variant_of": source["id"]} if source else {"out_of_scope": topic}
    return {"id": record_id, "question": question, "answerable": False,
            "task_type": "unanswerable", "validated": False,
            "provenance": {**provenance, **origin}}
