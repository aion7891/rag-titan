"""
Answer keys beyond required facts: other wordings of a fact, and claims an answer must not make.

    {"id": "g-0007", "question": "How soon must a lost laptop be reported?",
     "required_facts": ["24 hours"],
     "fact_variants": {"24 hours": ["one day", "twenty-four hours"]},
     "forbidden_claims": ["no need to report", "48 hours"]}

"fact_variants" lets a required fact be written another way: "Within one day." covers
"24 hours". "forbidden_claims" are what a wrong answer says: an answer that writes one fails,
whatever else it gets right (failure code FORBIDDEN_CLAIM). Both are matched like required
facts, as whole words with case ignored, so "not 48 hours" still holds "48 hours": keep a
claim specific. Both keys are optional; a record without them is scored exactly as before.
"""

from rag_titan.evaluation.stages.answer_metrics import fact_found
from rag_titan.evaluation.stages.spans import evidence_spans


def check_answer_keys(record):
    """
    Raise a ValueError naming the question when fact_variants or forbidden_claims is wrong.

    Args:
        record: a golden question or a query dict.
    """
    name = f"Question {record.get('id')!r}"
    variants = record.get("fact_variants")
    if variants is not None:
        if not isinstance(variants, dict):
            raise ValueError(f"{name}: 'fact_variants' must be a dict "
                             "{required fact: [other wordings]}")
        facts = record.get("required_facts") or []
        for fact, others in variants.items():
            if fact not in facts:
                raise ValueError(f"{name}: 'fact_variants' names {fact!r}, which is not one of "
                                 "its required_facts")
            if not _texts(others):
                raise ValueError(f"{name}: the variants of {fact!r} must be a list of texts")
    claims = record.get("forbidden_claims")
    if claims is not None and not _texts(claims):
        raise ValueError(f"{name}: 'forbidden_claims' must be a list of texts")


def _texts(values):
    """True for a list of non-empty texts."""
    return isinstance(values, list) and all(isinstance(value, str) and value.strip()
                                            for value in values)


def answer_key_problems(record, documents=None):
    """
    Return the problems of a record's forbidden claims, as sentences.

    A forbidden claim must not be in the expected answer or the gold evidence (the key would
    then fail its own right answer), nor be one of the required facts or their variants.

    Args:
        record: one golden question (already checked by check_answer_keys).
        documents: {doc_id: text}; when given, evidence spans without a quote are read there.
    """
    claims = record.get("forbidden_claims") or []
    if not claims:
        return []
    wanted = {text.strip().lower() for text in _wanted(record)}
    places = [("expected_answer", record.get("expected_answer") or "")]
    places += [("gold evidence", text) for text in _evidence_texts(record, documents)]

    problems = []
    for claim in claims:
        if claim.strip().lower() in wanted:
            problems.append(f"forbidden claim {claim!r} is also a required fact or a variant")
            continue
        for place, text in places:
            if fact_found(claim, text):
                problems.append(f"forbidden claim {claim!r} is in the {place}")
                break
    return problems


def _wanted(record):
    """Every wording an answer should hold: the required facts and their variants."""
    facts = list(record.get("required_facts") or [])
    for others in (record.get("fact_variants") or {}).values():
        facts += others
    return facts


def _evidence_texts(record, documents):
    """The text of each gold evidence item: its quote, or the span read in the documents."""
    texts = []
    for item in record.get("expected_evidence") or []:
        if isinstance(item, str):
            texts.append(item)
        elif isinstance(item, dict) and isinstance(item.get("quote"), str):
            texts.append(item["quote"])
        elif documents:
            try:
                doc_id, start, end = evidence_spans([item], documents)[0]
            except ValueError:
                continue                 # check_golden reports the broken span itself
            texts.append(documents[doc_id][start:end])
    return texts
