"""Documents, records and scripted judges for the golden judge tests (no real model)."""

import json

from rag_titan.evaluation.generate.passages import split_passages
from rag_titan.evaluation.judge import code_checks
from rag_titan.evaluation.judge.prompts import CLARITY
from rag_titan.evaluation.judge.view import judge_view
from rag_titan.evaluation.verify.index import PassageIndex
from rag_titan.llm import FunctionLLM

FILLER = " ".join(f"Rule {n} keeps the office records up to date for the team." for n in range(6))
DOCS = {
    "it.md": "# Equipment\n\nEvery laptop must be returned within 20 days after the last "
             f"working day. A lost laptop is reported to the help desk within one day. {FILLER}",
    "travel.md": "# Travel\n\nHotels must cost less than 150 euros per night. The meal "
                 f"allowance is 40 euros per day. {FILLER}",
    "old.md": f"# Appendix\n\nEvery laptop must be returned within 30 days. {FILLER}",
}
QUOTE = "Every laptop must be returned within 20 days after the last working day."
ANSWER = "Every laptop must be returned within 20 days. Ask the help desk for a box."


def record(**changes):
    """An answerable record about it.md; keyword arguments replace its keys."""
    start = DOCS["it.md"].index(QUOTE)
    base = {"id": "g-0001", "question": "How long do I have to return my laptop after leaving?",
            "expected_answer": ANSWER, "required_facts": ["20 days"], "answerable": True,
            "expected_evidence": [{"doc_id": "it.md", "start": start,
                                   "end": start + len(QUOTE), "quote": QUOTE}]}
    return {**base, **changes}


def index():
    """The passage index of DOCS."""
    return PassageIndex([p for name, text in sorted(DOCS.items())
                         for p in split_passages(name, text)])


def view_of(item, brief=None):
    """The judge view of a record."""
    return judge_view(item, code_checks(item, DOCS, brief), index(), brief)


def good_reply():
    """A reply that labels every key of an answerable record, every quote real."""
    return {"claims": [{"n": 1, "label": "supported", "quote": "returned within 20 days"},
                       {"n": 2, "label": "not_in_evidence", "quote": ""}],
            "answers_question": {"label": "yes", "reason": "it gives the time"},
            "facts": [{"n": 1, "label": "in_evidence", "quote": "within 20 days"}],
            "missing_key_facts": [],
            "evidence_proves": {"label": "partly", "reason": "the box is not in it"},
            "single_answer": {"label": "no", "quote": "returned within 30 days", "passage": 2},
            "answerable": {"label": "yes", "quote": "returned within 20 days", "passage": 1},
            "clear": {"label": "yes", "reason": "clear"},
            "brief": {"label": "fits", "reason": "a new employee would ask it"}}


def pass_reply():
    """A reply that passes every open check of record(expected_answer=QUOTE)."""
    return {"claims": [{"n": 1, "label": "supported", "quote": "returned within 20 days"}],
            "answers_question": {"label": "yes", "reason": "it gives the time"},
            "facts": [{"n": 1, "label": "in_evidence", "quote": "within 20 days"}],
            "missing_key_facts": [],
            "evidence_proves": {"label": "yes", "reason": "it says so"},
            "single_answer": {"label": "yes", "quote": "", "passage": None},
            "answerable": {"label": "yes", "quote": "returned within 20 days", "passage": 1},
            "clear": {"label": "yes", "reason": "clear"},
            "brief": {"label": "fits", "reason": "fits"}}


def fitting_reply(messages):
    """good_reply() for a record with ANSWER (two claims), else pass_reply()."""
    return good_reply() if "help desk for a box" in messages[-1]["content"] else pass_reply()


def clarity_part(messages, reply):
    """
    The reply to send: for the clarity prompt (asked apart), the "clear" part of a scripted
    reply (or the reply itself when it has no "clear": a referee's {"label", "reason"}).

    Args:
        messages: the messages the fake model got.
        reply: its scripted reply (a dict or a text).
    """
    if messages[0]["content"] != CLARITY["text"] or not isinstance(reply, dict):
        return reply
    return reply.get("clear", reply)


def scripted(name, log, reply=fitting_reply):
    """A judge that answers reply(messages) and logs its name for every real call."""
    def answer(messages):
        log.append(name)
        return json.dumps(clarity_part(messages, reply(messages)))
    return FunctionLLM(answer, model=name)


class Judge:
    """A judge that gives fixed replies, one per call (the last one again), and keeps the
    messages it was sent. Clarity calls (asked apart) go to "asked_clear" and get the "clear"
    part of the latest reply, so "sent" keeps the judge's own calls."""

    def __init__(self, *replies, model="judge-model"):
        self.replies, self.sent, self.asked_clear = list(replies), [], []
        self.llm = FunctionLLM(self._reply, model=model)

    def _reply(self, messages):
        clarity = messages[0]["content"] == CLARITY["text"]
        (self.asked_clear if clarity else self.sent).append(messages)
        reply = self.replies[max(min(len(self.sent), len(self.replies)) - 1, 0)]
        reply = clarity_part(messages, reply)
        return reply if isinstance(reply, str) else json.dumps(reply)
