"""Three linked documents and scripted models for the tests of questions on several passages."""

import json

from generate_fakes import verifier_reply, writer_reply

from rag_titan.evaluation.generate import split_passages
from rag_titan.evaluation.generate.prompts import LINKED
from rag_titan.evaluation.verify.prompts import CANNOT, ROUND_TRIP

DOCUMENTS = {
    "kettle.md": "The Nimbra K4 kettle was designed by Arto Kell for small kitchens. The Nimbra "
                 "K4 kettle weighs 1.2 kg when it is empty. Its body is made of brushed steel "
                 "and it boils one litre in four minutes.",
    "lamp.md": "The Wendro E1 desk lamp was also designed by Arto Kell. The Wendro E1 desk lamp "
               "weighs 2.5 kg with its heavy base. It gives a warm light and dims in five "
               "separate steps.",
    "studio.md": "Arto Kell runs a small design studio in the harbour town of Saltmere. The "
                 "studio employs nine people and opened its doors in 2011. Visitors can book a "
                 "tour of the workshop on most Fridays.",
}
PASSAGES = [p for name, text in sorted(DOCUMENTS.items()) for p in split_passages(name, text)]
WHOLE = {passage["text"] for passage in PASSAGES}


def fact(passage, quote, kind="fact"):
    start = passage["text"].index(quote)
    return {"statement": quote, "quote": quote, "kind": kind, "doc_id": passage["doc_id"],
            "start": passage["start"] + start, "end": passage["start"] + start + len(quote)}


def facts_of(passage):
    return [fact(passage, s.strip() + ".") for s in passage["text"].rstrip(".").split(". ")]


def linked_writer(messages):
    """Writes from the first offered fact of every passage: one required fact from each (a
    multi-hop question: from the last passage, its last hop)."""
    system, user = messages[0]["content"], messages[-1]["content"]
    if system != LINKED["text"]:
        return writer_reply(messages)
    task = json.loads(user.split("\n\nYour last")[0])
    labels = [min(label for label in task["facts"] if label[0] == letter)
              for letter in sorted({label[0] for label in task["facts"]})]
    quotes = [task["facts"][label] for label in labels]
    subject = " ".join(quotes[0].split()[1:4])
    return json.dumps({"question": f"What else is known about the maker of the {subject}?",
                       "expected_answer": " ".join(quotes),
                       "required_facts": [" ".join(q.rstrip(".").split()[-2:]) for q in
                                          (quotes[-1:] if task["type"] == "multi_hop" else quotes)],
                       "facts": labels})


def evidence_verifier(messages, alone_answers=False, other_hops=None):
    """
    Its round trip repeats the evidence; one passage alone is "cannot answer", unless
    alone_answers. A first hop with a whole other passage (check 4 of a multi-hop question)
    is "cannot answer" too, unless other_hops gives the reply (the record's answer: that
    passage is an alternative; any other text: another answer).
    """
    system, user = messages[0]["content"], messages[-1]["content"]
    if system == ROUND_TRIP["text"]:
        items = [line[2:] for line in user.split("Evidence:\n")[1].split("\n")
                 if line.startswith("- ")]
        if len(items) == 1 and not alone_answers:
            return CANNOT
        if len(items) > 1 and items[-1] in WHOLE:
            return CANNOT if other_hops is None else other_hops
        return " ".join(items)
    return verifier_reply(messages)
