"""
The prompt of the golden judge, with its version (kept in every verdict).

A judge only labels: each claim, each required fact, and a few yes/no questions, and it quotes
the words that prove each label. Code checks every quote (labels.py) and computes the scores
(scores.py): a judge never gives a score.
"""

JUDGE = {"version": "judge-1", "text": """\
You check one record of a golden question set: a question, the answer we expect, and the
evidence quoted from the documents. You do not answer the question; you check the record.

The user message gives the record, its numbered passages, and the JSON keys to reply with.
Reply with one JSON object holding only those keys:

"claims": one item per numbered claim of the expected answer:
  {"n": 1, "label": "supported" | "contradicted" | "not_in_evidence", "quote": "..."}
  supported: the evidence passages say it. contradicted: they say something else.
  not_in_evidence: they do not say it. For supported and contradicted, quote the exact words.
"answers_question": {"label": "yes" | "partly" | "no", "reason": "..."}
  Does the expected answer answer the question that was asked?
"facts": one item per numbered required fact:
  {"n": 1, "label": "in_evidence" | "said_differently" | "missing", "quote": "..."}
  Quote the exact words of the evidence passages for in_evidence and said_differently.
"missing_key_facts": [{"fact": "...", "quote": "..."}]
  Facts of the evidence that the question needs but no required fact holds; [] when none.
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

VERSIONS = {"judge": JUDGE["version"]}
