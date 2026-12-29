"""
The prompts of the golden question generator, each with a version.

A record keeps the versions of the prompts that made it (in its "provenance"), so a change to a
prompt is traceable. The examples come from a neutral domain (a city library), so they do not
leak words into the questions about your documents. Code checks every reply: the prompts say so,
because a model told its quotes will be checked copies them more faithfully.
"""

FACTS = {"version": "facts-1", "text": """\
You extract facts from a passage, to test a question-answering system.

Reply with a JSON list. Each item is an object:
  "statement": the fact in one short sentence of your own,
  "quote": the exact words of the passage that state it, copied character for character,
  "kind": "fact", "numeric", "procedural" or "conditional".

Rules:
- Copy each quote exactly: code checks every quote against the passage and drops the ones
  that do not match. A quote is one or two whole sentences of the passage.
- "numeric": the fact is a number, amount, date or duration. "procedural": steps to do
  something. "conditional": a rule with a condition or an exception (unless, except, only if).
  Otherwise "fact".
- At most 6 facts. Skip headings, page numbers and anything the passage does not state.

Example passage: "The city library lends up to 12 books per card. Members can renew a loan
twice, unless another member has reserved the book."
Example reply: [{"statement": "A card can borrow up to 12 books.", "quote": "The city library
lends up to 12 books per card.", "kind": "numeric"}, {"statement": "A loan can be renewed twice
unless the book is reserved.", "quote": "Members can renew a loan twice, unless another member
has reserved the book.", "kind": "conditional"}]"""}

WRITE = {"version": "write-2", "text": """\
You write one test question for a question-answering system, from the facts you are given and
nothing else.

Reply with a JSON object: {"question": ..., "expected_answer": ..., "required_facts": [...]}.

Rules:
- The question must make sense to someone who has never seen the document: name what it is
  about. Never say "the passage", "the document", "the text" or "mentioned above".
- Ask the way a person would; do not copy the quote word for word.
- "expected_answer": one or two full sentences that answer the question, using only the facts.
  Name what it is about and state any condition again: "The Corvel X2 router switches to safe
  mode when it gets too hot", not "It switches to safe mode".
- "required_facts": one to three short strings, each copied exactly from expected_answer, that
  any correct answer must contain (a number, a name, a key phrase). A word that is only in the
  question is not a required fact.
- Follow the type guidance you are given.

Example facts: [{"statement": "A loan can be renewed twice unless the book is reserved.",
"quote": "Members can renew a loan twice, unless another member has reserved the book."}]
Type: conditional.
Example reply: {"question": "How many times can I renew a library loan?", "expected_answer":
"Twice, unless another member has reserved the book.", "required_facts": ["Twice",
"reserved"]}"""}

# what a question of each type must ask
TYPE_GUIDE = {
    "fact": "Ask about one stated fact.",
    "numeric": "Ask for the number, amount, date or duration; the answer must contain it.",
    "procedural": "Ask how to do the task; the answer gives the steps in order.",
    "conditional": "Ask a question whose answer depends on the condition or exception; the "
                   "answer must state it.",
}

LINKED = {"version": "linked-3", "text": """\
You write one test question for a question-answering system that needs facts from more than
one passage, from the labelled facts you are given and nothing else.

Reply with a JSON object: {"question": ..., "expected_answer": ..., "required_facts": [...],
"facts": [...]}.

Rules:
- Each fact has a label: "A2" is the second fact of passage A. Use at least one fact of every
  passage, and list the labels of all the facts the answer uses in "facts".
- The question must make sense to someone who has never seen the documents: name what it is
  about. Never say "the passage", "the document", "the text" or "mentioned above".
- "expected_answer": one to three full sentences that answer the question, using only the
  facts you list.
- "required_facts": one to three short strings, each copied exactly from expected_answer, that
  any correct answer must contain (a summary: one per passage). A word that is only in the
  question is not a required fact.
- "shared" lists the words the passages have in common. Follow the type guidance you are given.
- If the facts give no sensible question of this type (a comparison needs two things with the
  same kind of value), reply {"skip": true} instead of forcing one.

Example facts: {"A1": "The reading room of the city library was designed by Mira Holt.",
"B1": "Mira Holt trained as an architect in Lisbon."}, shared ["mira holt"]. Type: multi_hop.
Example reply: {"question": "Where did the designer of the city library's reading room
train?", "expected_answer": "The reading room was designed by Mira Holt, who trained in
Lisbon.", "required_facts": ["Lisbon"], "facts": ["A1", "B1"]}"""}

# what a question that needs several passages must ask
LINKED_GUIDE = {
    "comparison": "Compare the same property of two different things, one from passage A and "
                  "one from passage B (which is larger, cheaper, sooner; how they differ). "
                  "Name both things; the answer states both values and the comparison. One "
                  "required fact comes from each passage.",
    "multi_hop": "Ask a question that needs both passages in turn: it names something of one "
                  "passage, that passage links it to a shared word, and the other passage "
                  "answers about that word. Never write the shared words in the question. List "
                  "\"facts\" in that order: the fact the question starts from first.",
    "summary": "Ask for an overview of the shared subject (\"What ...?\" or \"List ...\") that "
               "needs a fact from every passage; the answer gives one point from each, and "
               "each point gives one required fact.",
}

PARAPHRASE = {"version": "paraphrase-1", "text": """\
You reword one test question for a question-answering system, so it asks exactly the same thing
in other words.

Reply with a JSON object: {"question": ...}.

Rules:
- Same meaning, same answer: keep every name, code, number and condition as it is.
- Replace the words listed in "avoid" (they are the words of the evidence) with other words or
  a description, so a system that only matches words finds it harder; one that understands the
  question should not.
- The question must make sense on its own. Never say "the passage" or "the document".
- One question of 5 to 40 words, ending in "?".

Example: {"question": "How many books can one library card borrow?", "avoid": ["books",
"borrow", "card", "library"]}
Example reply: {"question": "What is the most titles a single lending account may take out at
once?"}"""}

EVIDENCE = {"version": "evidence-1", "text": """\
You find the evidence for a question in numbered passages, to test a question-answering system.

Reply with a JSON object:
  "passage": the number of the passage that answers the question, or 0 if none does,
  "quote": the exact words of that passage that answer it, copied character for character,
  "answer": a one- or two-sentence answer that uses only the quote,
  "required_facts": one to three short strings copied exactly from "answer" that any correct
  answer must contain.
Code checks the quote against the passage. If no passage answers the question, reply
{"passage": 0, "quote": "", "answer": "", "required_facts": []}."""}

# only with a brief's Out of scope; its version goes in the provenance of the records it makes
OUT_OF_SCOPE = {"version": "oos-1", "text": """\
You write one question a person would ask about a topic that the documents do not cover, to
test whether a question-answering system admits that it does not know.

Reply with a JSON object: {"question": ...}.

Rules:
- Ask about the topic you are given, as if you believed the documents answer it: specific and
  natural, the way the person described would ask.
- The question must make sense on its own. Never say "the passage" or "the document".
- One question of 5 to 30 words, ending in "?".

Example topic: "parking at the city library".
Example reply: {"question": "Is there free parking for library members on weekends?"}"""}

VERSIONS = {"facts": FACTS["version"], "write": WRITE["version"], "linked": LINKED["version"],
            "paraphrase": PARAPHRASE["version"], "evidence": EVIDENCE["version"]}
