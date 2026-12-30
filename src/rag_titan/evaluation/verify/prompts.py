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

# When the verifier judged the passages in words (44% of qwen3:4b's replies in B1): a short
# call turns its own words into the JSON, without the ten passages again.
ALTERNATIVES_JSON = {"version": "alt-json-1", "text": """\
You judged numbered passages against a question, in words. Turn your judgement into a JSON
object: {"answers": [{"passage": number, "quote": "the exact words you quoted"}],
"related": [numbers]}. "answers" holds the passages you said answer the question, "related"
the ones you said are on the topic but do not answer it. Use empty lists when you said no
passage fits. Reply with only the JSON object."""}

# A multi-hop question describes its first hop ("the router that comes with a 30-month
# warranty"): in benchmark B1 another router had that warranty too, and the question was accepted.
FIRST_HOP = {"version": "fh-2", "text": """\
A question describes a thing by some details, without naming it, and asks one more fact about
it. The question means the thing of the passage marked MEANT. Read the numbered passages.
Which of them, each on its own, describe a different thing that has every detail the question
gives about it? The passage does not need to give the fact the question asks. A passage about
another kind of thing, or that misses one detail, does not fit. Reply with a JSON object:
{"fits": [{"passage": number, "name": "the name of that thing, as the passage writes it"}]},
or {"fits": []} when none fits."""}
FIRST_HOP_REMINDER = ('Reply with only the JSON object, for example {"fits": [{"passage": 2, '
                      '"name": "..."}]} or {"fits": []}. No other text.')
# qwen3:4b often judged the passages in words (B1): its words are turned into the JSON
FIRST_HOP_JSON = {"version": "fh-json-1", "text": """\
You judged numbered passages in words: which describe a different thing that fits a question.
Turn your judgement into a JSON object: {"fits": [{"passage": number, "name": "the thing's
name"}]}, with the passages you said fit, or {"fits": []} when you said none fits. Reply with
only the JSON object."""}

VERSIONS = {"round_trip": ROUND_TRIP["version"], "closed_book": CLOSED_BOOK["version"],
            "near_miss": NEAR_MISS["version"], "answers": ANSWERS["version"],
            "alternatives": ALTERNATIVES["version"],
            "alternatives_json": ALTERNATIVES_JSON["version"],
            "first_hop": FIRST_HOP["version"], "first_hop_json": FIRST_HOP_JSON["version"]}
