"""
B3's ambiguous records: a question on a fact that a catalog page repeats with another value.

    pairs = ambiguous_records(documents, facts, "sheet-00*.md")

The B1 generator avoids such facts (it finds the conflict), so B3 writes these by code: the
question names the product, the answer and evidence are the sheet's sentence. The documents
disagree, so a judge must fail single_answer.
"""

import re
from fnmatch import fnmatch

QUESTIONS = {"warranty": "How long is the warranty of the {e}?",
             "weight": "How much does the {e} weigh?", "price": "How much does the {e} cost?",
             "battery": "How long does the battery of the {e} last on a full charge?",
             "assembly": "Where is the {e} assembled?", "designer": "Who designed the {e}?",
             "case": "What is the case of the {e} made of?",
             "refund": "Within how many days can the {e} be returned for the full price?"}


def ambiguous_records(documents, facts, skip):
    """
    [(record, fact)]: a question on each sheet fact a catalog page copies with another value.

    Args:
        documents: {doc_id: text} of the corpus.
        facts: the corpus's truth.
        skip: a glob of sheets to leave out (the brief skips them).
    """
    by_key = {f"{fact['doc_id']}:{fact['attribute']}": fact for fact in facts["facts"]}
    made = []
    for copy in facts["facts"]:
        fact = by_key.get(copy.get("copy_of")) if copy.get("same") is False else None
        if fact is None or fact["attribute"] not in QUESTIONS or fnmatch(fact["doc_id"], skip):
            continue
        sentence = documents[fact["doc_id"]][fact["start"]:fact["end"]]
        made.append(({"id": f"b3-{fact['doc_id'][:-3]}-{fact['attribute']}",
                      "question": QUESTIONS[fact["attribute"]].format(e=fact["entity"]),
                      "expected_answer": sentence, "required_facts": fact_words(sentence, fact),
                      "expected_evidence": [{"doc_id": fact["doc_id"], "start": fact["start"],
                                             "end": fact["end"], "quote": sentence}],
                      "answerable": True, "task_type": fact["kind"]}, fact))
    return made


def fact_words(sentence, fact):
    """
    The fact's values as the sentence writes them: a number with its unit ("36 months").

    Args:
        sentence: the fact's sentence.
        fact: the fact (its "values").
    """
    found = []
    for value in fact["values"]:
        match = re.search(rf"(?<!\d){re.escape(value)}(?:\s+\w+)?", sentence) \
            if value.isdigit() else None
        found.append(match.group(0) if match else value)
    return found
