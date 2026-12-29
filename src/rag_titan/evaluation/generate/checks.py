"""
The code checks of a written question: no model, only rules.

    problems = question_problems(reply, quotes)       # [] when the question passes

| Check | Rule |
| shape | 5 to 40 words, ending in "?" or starting like an instruction ("List ...") |
| leakage | no "the passage", "this document", "according to the text", "mentioned above", ... |
| dangling reference | no start with "it", "they", "this"...; no "this policy" without a name |
| facts in answer | every required fact is in the expected answer (check_golden() needs it) |
| facts add | at least one required fact is not just words of the question |
| answer in evidence | at least 70% of the answer's content words are in the quotes |
| not a copy | the question is not more than 80% the same as a quote |
"""

import re
from difflib import SequenceMatcher

from rag_titan.evaluation.golden_template import STOP_WORDS
from rag_titan.evaluation.stages.text import tokenize

LEAKS = ("the passage", "this passage", "the document", "this document", "the text says",
         "this text", "according to the", "mentioned above", "the above", "the excerpt",
         "the context", "the following", "the article", "given facts", "the facts")
# the labels of linked facts: "found in passage A2", "passages A and B" (not "passageway B")
LABEL_LEAK = re.compile(r"\bpassages?\s+[a-e]\d?\b", re.I)
DANGLING_START = {"it", "they", "them", "this", "that", "these", "those", "he", "she", "its"}
VAGUE = re.compile(r"\b(this|that|these|those) (policy|rule|rules|document|section|text|case|"
                   r"process|procedure|item|one|requirement)\b")
INSTRUCTIONS = {"list", "describe", "explain", "name", "give", "tell", "summarize", "summarise",
                "state", "outline", "show", "identify"}
MIN_WORDS, MAX_WORDS = 5, 40
EVIDENCE_SHARE = 0.7
COPY_SHARE = 0.8


def content_words(text):
    """The words that carry meaning: no stop words, a plural "s" removed."""
    words = [word for word in tokenize(text) if word not in STOP_WORDS]
    return {word[:-1] if len(word) > 3 and word.endswith("s") else word for word in words}


def answer_facts(facts, question):
    """
    The required facts that add something to the question.

    A fact whose content words are all in the question ("Pemba C3 drone" for "Where are
    Pemba C3 drones built?") is in every answer, right or wrong, so it proves nothing.

    Args:
        facts: the required facts of a record.
        question: its question.
    """
    asked = {word for word in content_words(question) if len(word) > 1}
    kept = []
    for fact in facts:
        words = {word for word in content_words(fact) if len(word) > 1}
        if not words or not words <= asked:
            kept.append(fact)
    return kept


def question_problems(reply, quotes, max_facts=3):
    """
    Return the problems of a written question as sentences ([] when it passes every check).

    Args:
        reply: the writer's JSON object: "question", "expected_answer", "required_facts".
        quotes: the evidence quotes it was written from.
        max_facts: the most required facts (a summary has one per passage, up to 5).
    """
    question, answer = reply.get("question"), reply.get("expected_answer")
    facts = reply.get("required_facts")
    if not isinstance(question, str) or not isinstance(answer, str) or not answer.strip():
        return ["question and expected_answer must be non-empty texts"]
    if not isinstance(facts, list) or not 1 <= len(facts) <= max_facts or \
            not all(isinstance(fact, str) and fact.strip() for fact in facts):
        return [f"required_facts must be a list of 1 to {max_facts} non-empty texts"]
    return (_shape(question) + _leaks(question, answer) + _dangling(question)
            + _facts_in_answer(facts, answer) + _facts_add(facts, question)
            + _in_evidence(answer, quotes) + _copies(question, quotes))


def question_text_problems(question):
    """The checks that need only the question: shape, leakage, dangling reference."""
    if not isinstance(question, str) or not question.strip():
        return ["the question must be a non-empty text"]
    return _shape(question) + _leaks(question, "") + _dangling(question)


def _shape(question):
    words = question.split()
    problems = []
    if not MIN_WORDS <= len(words) <= MAX_WORDS:
        problems.append(f"the question has {len(words)} words; use {MIN_WORDS} to {MAX_WORDS}")
    if not question.strip().endswith("?") and words and \
            words[0].lower().strip(",:") not in INSTRUCTIONS:
        problems.append('the question must end with "?" or be an instruction such as "List ..."')
    return problems


def _leaks(question, answer):
    found = [phrase for phrase in LEAKS if phrase in question.lower() or phrase in answer.lower()]
    found += [match.group() for text in (question, answer) for match in LABEL_LEAK.finditer(text)]
    return [f'it refers to its source ("{found[0]}"): name the subject instead'] if found else []


def _dangling(question):
    first = tokenize(question)[:1]
    if (first and first[0] in DANGLING_START) or VAGUE.search(question.lower()):
        return ["the question is not self-contained: say what it is about, not 'it' or 'this'"]
    return []


def _facts_in_answer(facts, answer):
    missing = [fact for fact in facts if fact.lower().strip() not in answer.lower()]
    return [f"required facts not copied from the expected answer: {missing}"] if missing else []


def _facts_add(facts, question):
    if answer_facts(facts, question):
        return []
    return ["the required facts only repeat the question: copy the words of the answer that "
            "the question does not say"]


def _in_evidence(answer, quotes):
    words = content_words(answer)
    if not words:
        return ["the expected answer has no content words"]
    covered = len(words & set().union(*map(content_words, quotes))) / len(words)
    if covered < EVIDENCE_SHARE:
        return [f"only {covered:.0%} of the answer's words are in the evidence; "
                "use the facts only"]
    return []


def _copies(question, quotes):
    for quote in quotes:
        if SequenceMatcher(None, question.lower(), quote.lower()).ratio() > COPY_SHARE:
            return ["the question copies the quote; ask it in your own words"]
    return []
