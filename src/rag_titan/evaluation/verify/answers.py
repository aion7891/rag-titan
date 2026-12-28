"""
Checks 2 and 3 of the cascade: answer the question again, with and without the evidence.

    trip = round_trip(verifier, record)     # {"agree", "f1", "coverage", "answer", "declined"}
    book = closed_book(verifier, record)    # {"correct", ...}: right without any documents?

Round trip: the verifier sees only the question and the quotes. Its answer agrees with the
expected answer when it holds every required fact that is not just words of the question
(whole words: "7 hours" is not in "37 hours"); a record with no such fact needs a word
overlap (token F1) of 0.5 or more. "Cannot answer" fails. This catches answers that do not
follow from the evidence and questions that are ambiguous. Closed book: the same question
with no evidence. A right answer means the question tests what the model already knows, not
retrieval.
"""

from rag_titan.evaluation.generate.checks import answer_facts
from rag_titan.evaluation.runtime import strip_thinking
from rag_titan.evaluation.stages.answer_metrics import required_fact_coverage, token_scores
from rag_titan.evaluation.verify.prompts import CANNOT, CLOSED_BOOK, DO_NOT_KNOW, ROUND_TRIP

MIN_F1 = 0.5


def compare(answer, record):
    """
    Return {"agree", "f1", "coverage"}: the answer against the record's expected answer.

    The required facts decide: the answer agrees when it holds every one that adds to the
    question. F1 says mostly how an answer is worded (in benchmark B2 a right one-sentence
    answer to a short human answer scored 0.27), so it decides only for a record with no
    such fact.

    Args:
        answer: the verifier's answer.
        record: the golden record ("question", "expected_answer", "required_facts").
    """
    facts = answer_facts(record.get("required_facts") or [], record.get("question") or "")
    f1 = token_scores(answer, record["expected_answer"])["answer_f1"]
    if not facts:
        return {"agree": f1 >= MIN_F1, "f1": f1, "coverage": 0.0}
    coverage = required_fact_coverage(answer, facts)
    return {"agree": coverage == 1, "f1": f1, "coverage": coverage}


def round_trip(verifier, record):
    """Answer from the evidence only and compare it with the expected answer."""
    evidence = "\n".join(f"- {item['quote']}" for item in record["expected_evidence"])
    reply = strip_thinking(verifier.ask(ROUND_TRIP["text"],
                                        f"Question: {record['question']}\n\nEvidence:\n{evidence}"))
    declined = CANNOT in reply.upper()
    result = compare(reply, record) if not declined else {"agree": False, "f1": 0.0,
                                                           "coverage": 0.0}
    return {**result, "answer": reply, "declined": declined}


def closed_book(verifier, record):
    """Answer with no evidence; "correct" means the documents were not needed."""
    reply = strip_thinking(verifier.ask(CLOSED_BOOK["text"], f"Question: {record['question']}"))
    declined = DO_NOT_KNOW in reply.upper()
    if declined or not record.get("expected_answer"):
        return {"correct": False, "answer": reply, "declined": declined}
    return {"correct": compare(reply, record)["agree"], "answer": reply, "declined": False}
