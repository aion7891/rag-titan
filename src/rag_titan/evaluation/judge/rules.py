"""
The code layer of the golden judge: what code can decide about a golden record, with no model.

    result = code_checks(record, documents, brief)
    result["checks"]["correctness"]   # {"outcome": "fail", "reason": "numbers not in ..."}
    result["claims"]                  # [{"text": ..., "code": "copied" | "wrong_number" | None}]

Each of the 8 checks gets an outcome: "pass" or "fail" when code is sure, "open" when the
judges decide (the reason says what code saw), "n/a" when it does not apply (an unanswerable
question has no answer to check). Code says "pass" only where it cannot be wrong; whether an
answer really answers its question is always left to the judges.

| Check | Code fails it when | Code passes it when |
| correctness | a number is not in the evidence, nor worked out from it | never |
| faithfulness | a claim has such a number | every claim is word for word in it |
| completeness | no required facts, or one is not in the answer | never |
| evidence_fit | a quote is not found, a number is next to it, or no required fact in it | never |
| single_answer | conflicting_evidence is recorded | never |
| answerable | marked unanswerable with evidence; answerable without | answerable, quotes found |
| clear_question | the wording rules fail (keyword, noisy styles: n/a) | never |
| fits_brief | the evidence is under the brief's Skip | no brief, code sections, its Out of scope |
"""

from rag_titan.evaluation.brief_match import skip_hits
from rag_titan.evaluation.generate.checks import question_text_problems
from rag_titan.evaluation.golden import check_golden
from rag_titan.evaluation.judge.claims import copied, normal, split_claims
from rag_titan.evaluation.judge.numbers import compare_numbers, numbers_of
from rag_titan.evaluation.stages.spans import evidence_spans

CHECKS = ("correctness", "faithfulness", "completeness", "evidence_fit", "single_answer",
          "answerable", "clear_question", "fits_brief")
CODE_SECTIONS = {"focus", "skip", "out_of_scope"}        # applied by code, nothing to judge
ROUGH_STYLES = ("keyword", "noisy")      # search words and typos on purpose (styles.py)
NEARBY = 300                                             # characters around a quote
# check_golden()'s problems, by the check they fail (any other one is about the evidence)
PROBLEMS = (("no gold evidence", "evidence_fit"), ("no expected_answer", "correctness"),
            ("required fact", "completeness"), ("marked unanswerable", "answerable"))
ANSWER_CHECKS = ("correctness", "faithfulness", "completeness", "evidence_fit",
                 "single_answer")


def code_checks(record, documents, brief=None):
    """
    Return {"checks": {check: {"outcome", "reason"}}, "claims": [{"text", "code"}]}.

    Args:
        record: one golden record.
        documents: {doc_id: text} of the documents the golden set was made from.
        brief: a loaded brief (brief.load_brief()) or None.
    """
    if not isinstance(documents, dict) or not documents:
        raise ValueError("code_checks needs the documents: {doc_id: text}")
    problems = _problems(record, documents)
    checks = {name: _outcome("open", "a judge decides") for name in CHECKS}
    checks["clear_question"] = _clear(record.get("question"), record.get("style"))
    claims = []
    if record.get("answerable", True) is False:
        for name in ANSWER_CHECKS:
            checks[name] = _outcome("n/a", "an unanswerable question has no answer to check")
        checks["answerable"] = _outcome("open", "a judge searches the documents for an answer")
        spans = []
    else:
        spans = _spans(record, documents)
        if spans:
            claims = _answer_checks(record, spans, documents, checks)
        if record.get("conflicting_evidence"):
            names = sorted({item.get("doc_id", "?") for item in record["conflicting_evidence"]})
            checks["single_answer"] = _outcome("fail", "the documents disagree: "
                                               + ", ".join(names))
    checks["fits_brief"] = _fits(brief, record, spans, documents)
    for name, found in problems.items():          # a problem always wins over a pass
        if found:
            checks[name] = _outcome("fail", "; ".join(found))
    return {"checks": checks, "claims": claims}


def _problems(record, documents):
    """check_golden()'s problems of the record, by the check they fail."""
    found = {name: [] for name in CHECKS}
    for problem in check_golden([record], documents)["problems"]:
        text = problem["problem"]
        found[next((check for start, check in PROBLEMS if text.startswith(start)),
                   "evidence_fit")].append(text)
    if found["correctness"]:                     # no answer: nothing is faithful or complete
        found["faithfulness"] = found["completeness"] = list(found["correctness"])
    return found


def _spans(record, documents):
    """The (doc_id, start, end) of the evidence quotes; [] when one cannot be trusted."""
    evidence = record.get("expected_evidence") or []
    try:
        spans = evidence_spans(evidence, documents)
    except ValueError:
        return []
    for item, (doc, start, end) in zip(evidence, spans):
        saved = item.get("quote") if isinstance(item, dict) else None
        if saved is not None and documents[doc][start:end] != saved:
            return []
    return spans


def _answer_checks(record, spans, documents, checks):
    """Decide what code can about an answerable record with sound quotes; return its claims."""
    quotes = "\n".join(documents[doc][start:end] for doc, start, end in spans)
    nearby = "\n".join(documents[doc][max(0, start - NEARBY):end + NEARBY]
                       for doc, start, end in spans)
    answer = record.get("expected_answer") or ""
    numbers = compare_numbers(answer, quotes, nearby)
    claims = [_claim(text, quotes, nearby) for text in split_claims(answer)]
    checks["answerable"] = _outcome("pass", "answerable, and its quotes are in the documents")
    if numbers["wrong"]:
        checks["correctness"] = _outcome("fail", "numbers not in the evidence: "
                                         + "; ".join(numbers["wrong"]))
    elif numbers["derived"]:
        checks["correctness"] = _outcome("open", "worked out from the evidence numbers: "
                                         + ", ".join(numbers["derived"]))
    if any(claim["code"] == "wrong_number" for claim in claims):
        checks["faithfulness"] = _outcome("fail", "a claim has a number the evidence lacks")
    elif claims and all(claim["code"] == "copied" for claim in claims):
        checks["faithfulness"] = _outcome("pass", "every claim is word for word in the evidence")
    facts = record.get("required_facts") or []
    if numbers["elsewhere"]:
        checks["evidence_fit"] = _outcome("fail", "the quote is too short: "
                                          + ", ".join(numbers["elsewhere"])
                                          + " is next to it, not in it")
    elif facts and not any(holds_fact(fact, quotes) for fact in facts):
        checks["evidence_fit"] = _outcome("fail", "the evidence holds none of the required "
                                          "facts: " + "; ".join(facts[:3]))
    checks["completeness"] = _completeness(record, answer)
    return claims


def holds_fact(fact, quotes):
    """
    True when the quotes hold the required fact: its words, else all its numbers ("24-month"
    in "24 months"), else all its longer words in any order.

    Args:
        fact: one required fact.
        quotes: the evidence quotes' text.
    """
    if f" {normal(fact)} " in f" {normal(quotes)} ":
        return True
    numbers = {number["value"] for number in numbers_of(fact)}
    if numbers:
        return numbers <= {number["value"] for number in numbers_of(quotes)}
    words = {word for word in normal(fact).split() if len(word) > 2}
    return bool(words) and words <= set(normal(quotes).split())


def _claim(text, quotes, nearby):
    """One claim, with what code knows of it."""
    if compare_numbers(text, quotes, nearby)["wrong"]:
        return {"text": text, "code": "wrong_number"}
    return {"text": text, "code": "copied" if copied(text, quotes) else None}


def _completeness(record, answer):
    """Fail without required facts; else open, naming the numbers no required fact holds."""
    facts = record.get("required_facts") or []
    if not facts:
        return _outcome("fail", "no required_facts: the answer's key facts are not listed")
    held = " ".join(facts).lower()
    loose = [number["text"] for number in numbers_of(answer) if number["text"].lower() not in held]
    if loose:
        return _outcome("open", "numbers of the answer in no required fact: " + ", ".join(loose))
    return _outcome("open", "a judge decides")


def _clear(question, style):
    """Fail on the wording rules; else open (a judge reads it as a person would)."""
    if style in ROUGH_STYLES:
        return _outcome("n/a", f"a {style} rewording on purpose: not held to the wording")
    problems = question_text_problems(question)
    if problems:
        return _outcome("fail", problems[0])
    return _outcome("open", "a judge decides")


def _fits(brief, record, spans, documents):
    """Fail on Skip; pass without a brief, with code sections only or for an Out of scope topic
    the brief asked for (the judges never see that section); else open."""
    if brief is None:
        return _outcome("pass", "no brief")
    hits = skip_hits(brief, spans, documents)
    if hits:
        return _outcome("fail", "the evidence is under the brief's Skip: " + ", ".join(hits))
    topic = (record.get("provenance") or {}).get("out_of_scope")
    if record.get("answerable") is False and topic in brief["changed"].get("out_of_scope", []):
        return _outcome("pass", f"written for the brief's Out of scope: {topic}")
    if set(brief["changed"]) <= CODE_SECTIONS and not brief["notes"]:
        return _outcome("pass", "the brief sets only Focus, Skip and Out of scope (code)")
    return _outcome("open", "a judge compares it with the brief")


def _outcome(outcome, reason):
    return {"outcome": outcome, "reason": reason}
