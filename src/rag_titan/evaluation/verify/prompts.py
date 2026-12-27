"""
The prompts of the verifier, each with a version (kept in every record's provenance).

The verifier answers in plain text, not JSON: small models answer more reliably that way, and
the answer is compared with the expected one by code (required facts and word overlap).
"""

CANNOT = "CANNOT ANSWER"
DO_NOT_KNOW = "I DO NOT KNOW"

ROUND_TRIP = {"version": "rt-1", "text": f"""\
Answer the question using only the evidence below. Reply with the answer only, in one or two
sentences. If the evidence does not answer the question, reply exactly: {CANNOT}"""}

CLOSED_BOOK = {"version": "cb-1", "text": f"""\
Answer the question from what you know, in one or two sentences. If you do not know the
answer, reply exactly: {DO_NOT_KNOW}"""}

NEAR_MISS = {"version": "nm-1", "text": """\
You turn a question that some documents answer into a similar question that they do not answer,
to test whether a question-answering system admits it does not know.

Change one detail of the question (a thing, a place, an attribute) into a similar one that the
evidence does not mention. Keep the rest of the question as it is, so it still sounds like it
belongs. Reply with a JSON object: {"question": "..."}.

Example question: "How many books can I borrow with one library card?"
Evidence: "The city library lends up to 12 books per card."
Example reply: {"question": "How many films can I borrow with one library card?"}"""}

ANSWERS = {"version": "ans-2", "text": """\
Read the question and the numbered passages. Which passages, each on its own, answer the
question? Reply with a JSON object: {"answers": [the numbers of those passages]}, or
{"answers": []} when none of them answers it."""}
# Repeated after the passages: small models forget a format given 20 passages earlier (B1).
ANSWERS_REMINDER = ('Reply with only the JSON object {"answers": [numbers]}, for example '
                    '{"answers": [3]} or {"answers": []}. No other text.')

ALTERNATIVES = {"version": "alt-1", "text": """\
Read the question and the numbered passages. Judge each passage on its own:
- it answers the question: copy the exact words of the passage that answer it;
- it is on the same topic but does not answer the question;
- it is unrelated: leave it out.
Reply with a JSON object: {"answers": [{"passage": number, "quote": "exact words"}],
"related": [numbers]}. Use empty lists when no passage fits."""}
ALTERNATIVES_REMINDER = ('Reply with only the JSON object, for example {"answers": [{"passage": '
                         '2, "quote": "..."}], "related": [4]} or {"answers": [], "related": '
                         '[]}. No other text.')

VERSIONS = {"round_trip": ROUND_TRIP["version"], "closed_book": CLOSED_BOOK["version"],
            "near_miss": NEAR_MISS["version"], "answers": ANSWERS["version"],
            "alternatives": ALTERNATIVES["version"]}
