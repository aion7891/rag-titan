"""A scripted writer and verifier that behave like good models, for the generator tests."""

import json
import re

from rag_titan.evaluation.generate.prompts import EVIDENCE, FACTS, PARAPHRASE, WRITE
from rag_titan.evaluation.verify.prompts import (
    ALTERNATIVES,
    ANSWERS,
    CLOSED_BOOK,
    FIRST_HOP,
    NEAR_MISS,
    ROUND_TRIP,
)
from rag_titan.llm import FunctionLLM

DOCUMENTS = {
    "travel.md": "The daily meal allowance is 40 euros for every traveller. Hotels must cost "
                 "less than 150 euros per night in every city.\n\nEconomy class is required for "
                 "all flights under six hours. Book every hotel through the company travel "
                 "portal before you leave.",
    "it.md": "Every laptop must be returned within 14 days after the last working day. A lost "
             "laptop is reported to the IT help desk within one day of noticing it.\n\nPasswords "
             "are changed every 90 days on every company account.",
}


def sentences(text):
    return [s.strip() + "." for s in re.split(r"\.\s+", text) if len(s.split()) >= 4]


def writer_reply(messages):
    system, user = messages[0]["content"], messages[-1]["content"]
    if system == FACTS["text"]:
        return json.dumps([{"statement": s, "quote": s,
                            "kind": "numeric" if re.search(r"\d", s) else "fact"}
                           for s in sentences(user)])
    if system == WRITE["text"]:
        quote = json.loads(user.split("\n\nYour last")[0])["facts"][0]["quote"]
        words = re.findall(r"[A-Za-z]+", quote)
        subject = " ".join(words[1:4]).lower()
        fact = (re.findall(r"\d+ \w+", quote) or [" ".join(words[-2:])])[0]
        return json.dumps({"question": f"What should staff know about {subject} at work?",
                           "expected_answer": quote, "required_facts": [fact]})
    if system == PARAPHRASE["text"]:       # rewords the evidence's words: reversed, so unique
        task = json.loads(user.split("\n\nYour last")[0])
        words = [w[::-1] if w.lower() in task["avoid"] else w for w in task["question"].split()]
        return json.dumps({"question": " ".join(words)})
    if system == NEAR_MISS["text"]:
        question = re.search(r"Question: (.*)", user).group(1)
        return json.dumps({"question": question.replace("know about", "know about the weekly")})
    if system == EVIDENCE["text"]:
        passage = re.search(r"\[1\] (.*?)(\n\n\[|\Z)", user, re.S).group(1)
        quote = sentences(passage)[0]
        return json.dumps({"passage": 1, "quote": quote, "answer": quote,
                           "required_facts": [(re.findall(r"\d+ \w+", quote)
                                               or [quote.split()[-2]])[0]]})
    return verifier_reply(messages)          # one model in both roles


def verifier_reply(messages):
    system, user = messages[0]["content"], messages[-1]["content"]
    if system == ROUND_TRIP["text"]:
        return user.split("Evidence:\n- ")[1].split("\n")[0]       # repeats the quote
    if system == CLOSED_BOOK["text"]:
        return "I DO NOT KNOW"
    if system == ANSWERS["text"]:
        return json.dumps({"answers": []})
    if system == ALTERNATIVES["text"]:
        return json.dumps({"answers": [], "related": []})
    if system == FIRST_HOP["text"]:
        return json.dumps({"fits": []})
    raise AssertionError(f"unexpected prompt: {system[:40]}")


class Models:
    """The two scripted models, counting the calls they really receive."""

    def __init__(self):
        self.calls = {"writer": 0, "verifier": 0}
        self.writer = FunctionLLM(self._count("writer", writer_reply), model="writer-model")
        self.verifier = FunctionLLM(self._count("verifier", verifier_reply), model="checker")

    def _count(self, name, reply):
        def counted(messages):
            self.calls[name] += 1
            return reply(messages)
        return counted
