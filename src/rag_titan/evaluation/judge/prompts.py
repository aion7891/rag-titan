"""
The prompt of the golden judge, with its version (kept in every verdict).

A judge only labels: each claim, each required fact, and a few yes/no questions, and it quotes
the words that prove each label. Code checks every quote (labels.py) and computes the scores
(scores.py): a judge never gives a score.
"""

JUDGE = {"version": "judge-2", "text": """\
You check one record of a golden question set: a question, the answer we expect, and the
evidence quoted from the documents. You do not answer the question; you check the record.

The user message gives the record, its numbered passages, and the JSON keys to reply with.
Reply with one JSON object holding only those keys:

"claims": one item per numbered claim of the expected answer:
  {"n": 1, "label": "supported" | "contradicted" | "not_in_evidence", "quote": "..."}
  supported: the evidence passages say it. contradicted: they say something else.
  not_in_evidence: they do not say it. For supported and contradicted, quote the exact words.
"answers_question": {"label": "yes" | "partly" | "no", "reason": "..."}
  Does the expected answer answer the question that was asked? partly: it leaves out a step,
  number, name or condition that the question asks for and the evidence gives.
"facts": one item per numbered required fact:
  {"n": 1, "label": "in_evidence" | "said_differently" | "missing", "quote": "..."}
  Quote the exact words of the evidence passages for in_evidence and said_differently.
"missing_key_facts": [{"fact": "...", "quote": "..."}]
  Read the evidence quotes sentence by sentence. List each step, number, name or condition
  that the question asks for but the expected answer leaves out, with the evidence words that
  give it. Only what the question needs, not extra details. [] when nothing is left out.
"evidence_proves": {"label": "yes" | "partly" | "no", "reason": "..."}
  Do the evidence quotes alone prove the expected answer?
"answerable": {"label": "yes" | "no", "quote": "...", "passage": number}
  Does any passage answer the question? For yes, quote it and give its number.
"single_answer": {"label": "yes" | "no", "quote": "...", "passage": number}
  Is there one right answer? For no, quote the passage that gives a different answer.
"clear": {"label": "yes" | "no", "reason": "..."}
  Would a person understand the question without seeing the documents?
"brief": {"label": "fits" | "off", "reason": "..."}
  Does the question fit what the brief says the user wants to test?

Rules:
- Use only the passages given. Never use what you know.
- A quote is words copied exactly from one passage, never your own words.
- Judge the record as written: do not fix it.
- Reply with the JSON object only."""}

# the reply of each key: (its labels, the labels that need a quote, whether the quote names
# its passage); labels.py checks every reply against it, view.py shows it in the template
REPLY = {"claims": (("supported", "contradicted", "not_in_evidence"),
                    ("supported", "contradicted"), False),
         "answers_question": (("yes", "partly", "no"), (), False),
         "facts": (("in_evidence", "said_differently", "missing"),
                   ("in_evidence", "said_differently"), False),
         "missing_key_facts": ((), (), False),
         "evidence_proves": (("yes", "partly", "no"), (), False),
         "answerable": (("yes", "no"), ("yes",), True),
         "single_answer": (("yes", "no"), ("no",), True),
         "clear": (("yes", "no"), (), False),
         "brief": (("fits", "off"), (), False)}

ADJUDICATE = {"version": "adjudicate-4", "text": """\
Two checkers looked at one record of a golden question set and disagreed on some checks. You
decide those checks. Read the record and its passages first, then both checkers' labels: they
can both be wrong. Decide from the passages only.

For each disputed check, reply:
  pass: the record is right on this check;
  fail: the record is wrong on it;
  unsure: the passages do not settle it.
Proof: for a pass, copy the exact words of the passage that prove it and give the passage
number. For a fail, give the reason, and quote the passage when one says something else.
single_answer: quote the passage that gives the answer (or the other answer). clear_question
and fits_brief: give a reason.
answerable is different: it has no outcome. Fill found_in_passages: yes when a passage answers
the question (quote it and give its number), no when none does, unsure when you cannot tell.

Reply with the JSON object only."""}

# what each check asks, for the adjudicator
MEANING = {"correctness": "the expected answer is right and answers the question",
           "faithfulness": "every claim of the expected answer is in the evidence passages",
           "completeness": "the answer leaves out no step, number, name or condition the question "
                    "asks for and the evidence gives",
           "evidence_fit": "the evidence quotes alone prove the expected answer",
           "single_answer": "the documents give only one right answer",
           # answerable: found_in_passages yes or no, never pass or fail (adjudicate.py)
           "answerable": "does any passage answer the question? found_in_passages yes: quote "
                         "it; no: nothing to quote",
           "clear_question": "a person understands the question without the documents",
           "fits_brief": "the question fits what the brief says the user wants to test"}

VERSIONS = {"judge": JUDGE["version"], "adjudicate": ADJUDICATE["version"]}
