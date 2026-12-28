# Golden generation reference

How `generate_golden()` and `golden_from_questions()` write and check golden questions: every
step, check, threshold and output, and what the benchmarks B1 and B2 measured. For a
walk-through, see the recipe [Generate a golden set](cookbook/generate-golden.md).

## The two functions

```python
from rag_titan.evaluation import generate_golden, golden_from_questions
from rag_titan.llm import OllamaLLM

result = generate_golden(files=["docs/"], size=50, llm=OllamaLLM("gemma3:4b"),
                         verifier=OllamaLLM("qwen3:4b"))
mine = golden_from_questions(["How many leave days do I get?"], files=["docs/"],
                             llm=OllamaLLM("gemma3:4b"), verifier=OllamaLLM("qwen3:4b"))
```

| Argument | Default | Meaning |
|---|---|---|
| `files` or `documents` | | file or folder paths, or `{doc_id: text}` |
| `size` | 50 | how many questions to aim for (`generate_golden` only) |
| `llm` | required | the model that writes (any rag-titan LLM) |
| `verifier` | `llm` | the model that checks; a different model is the better check |
| `output` | `golden.json` | where to write; an existing file is never overwritten (`-v2`, `-v3`, ...) |
| `workspace` | `.rag_titan_eval` | the folder of the reply cache `cache.sqlite` |
| `seed` | 0 | the same seed, cache and `workers` give the same set |
| `mix` | the default mix | `{task_type: share}` of the question types |
| `workers` | 1 | questions written at the same time (threads) |
| `max_calls` | none | the most real calls to each model; the run stops cleanly at the limit |
| `keep_parametric` | False | keep questions the verifier answers without the documents (tagged `parametric`) |
| `include_review` | False | also write the questions waiting for review, each with `"decision"` |
| `show` | True | print the summary |

`generate_golden()` returns `{"questions", "review", "quality", "summary", "path"}`:
accepted records, records waiting for review, the quality numbers, the printed summary and the
path written. `golden_from_questions()` returns the same without `quality`. On the command line:
`rag-titan golden --files docs/ --size 50` and
`rag-titan golden --files docs/ --questions questions.txt --verify` (see [Command line](cli.md#generate-golden-questions)).

## The plan

The documents are split into passages of about 200 words at paragraph and sentence breaks
(at least 40 words; shorter ones join their neighbour). Passages under 25 words are not used as
seeds. Questions are spread over documents by the **square root** of their word count: a
document four times longer gets twice as many questions.

| Type | Default share | What it asks |
|---|---|---|
| `fact` | 43% | one stated fact |
| `procedural` | 21% | how to do a task; the answer gives the steps |
| `numeric` | 14% | a number, amount, date or duration |
| `conditional` | 7% | an answer that depends on a condition or exception |
| `unanswerable` | 14% | a near miss the documents do not answer |

Shares are rounded by largest remainder, so they add up to `size`. The plan has 1.7 times more
seeds than questions, because many candidates fail a check. Comparison, multi-hop and summary
questions come in 0.16.3.

## Writing a question

**Step A, facts.** The writing model lists facts from one passage, each with an exact quote of
at least 3 words. Code finds each quote in the passage (spacing differences are tolerated) and
gives it document offsets; a quote that is not there is dropped. Facts are extracted once per
passage and shared by its questions; a fact already used is not asked again.

**Step B, the question.** The model writes `question`, `expected_answer` and `required_facts`
from the chosen facts only. Code checks the reply; a failure gets one retry that names the
problem, then the candidate is dropped.

| Check | Rule |
|---|---|
| shape | 5 to 40 words, ends with "?" or starts with an instruction ("List", "Describe", ...) |
| no leak | no "the passage", "the document", "according to the", "mentioned above", ... |
| self-contained | does not start with "it", "they", "this", ... and has no "this policy", "that rule" |
| facts in answer | every required fact is copied from the expected answer |
| facts add | at least one required fact is more than words of the question ("Pemba C3 drone" for "Where are Pemba C3 drones built?" is not: every answer holds it); the others are left out of the record |
| answer from evidence | at least 70% of the answer's content words are in the quotes |
| not a copy | the question is not more than 80% the same as a quote |

## Verification

| Check | What the verifier does | Fails when |
|---|---|---|
| round trip | answers the question from the evidence alone | it misses a required fact (whole words: "7 hours" is not in "37 hours"), or it says it cannot answer; a record whose facts all repeat the question needs token F1 0.5 or more with the expected answer instead |
| closed book | answers without any document | it answers right: the question tests memory, not your documents (unless `keep_parametric`) |
| alternatives | judges the 10 best other passages (BM25) in one call: which answer it, with a quote, and which are only on the topic | never drops; a passage that answers differently is a **conflict**, and the question waits for review; so does a question whose check could not be read |
| type | code confirms the type from the record | a numeric answer's numbers are not in the quote (factor 0.6) |

**Alternatives.** Policies repeat: the same rule in two handbooks. A RAG that retrieves the
second copy found the answer too, so the record keeps it:

| Field | Holds | Found when |
|---|---|---|
| `alternative_evidence` | `{"doc_id", "start", "end", "quote"}` | the passage answers, its quote is in it, and the round trip on that passage alone gives the same answer |
| `related_evidence` | `{"doc_id", "start", "end"}` (the whole passage) | the passage is on the topic, or "answers" but the round trip on it cannot answer |
| `conflicting_evidence` | the span, its quote and the verifier's `"answer"` | the round trip on that passage gives a different answer: the documents contradict each other |

Scoring counts a retrieved alternative as found (see
[alternatives in scoring](stage-evaluation.md#a-query)). A quote that is not in its passage
(counted as `unverified`) never makes an alternative, but the passage still gets the round
trip: a different answer is a conflict, with the whole passage as its span. A reply in words
instead of JSON is turned into JSON by a short second call that sees only that reply (prompt
`alt-json-1`; qwen3:4b answered in words 44% of the time in B1). A reply that still cannot be
read sends the question to review, tagged `alternatives_unchecked`, with a note; its `checks`
list leaves out `"alternatives"`. A conflict's `note` names the passage and its answer;
a person decides which document is right. `check_golden` checks these spans like
`expected_evidence`. Unanswerable questions skip this check: their search check is the same idea.

**Type confirmation** reads the record, because models do not always write the type asked:

| Observed | Type |
|---|---|
| `answerable` is false | unanswerable |
| the answer gives steps: "then", "finally", "First, ...", numbered | procedural |
| the answer states a condition: "if", "unless", "except", "provided that" | conditional |
| a required fact holds a number on its own ("45 days"; not the 6 of "V6") | numeric |
| otherwise | fact |

## Confidence

Confidence is the product of one factor per check:

| Factor | Value |
|---|---|
| round trip | 1 when the verifier's answer agrees (see the round trip above) |
| closed book | 1 (a correct closed-book answer drops the question instead) |
| alternatives | 1 if no other passage answers, 0.95 if some answer the same, 0.4 if one conflicts |
| type | 1, or 0.6 when a numeric answer's numbers are not in the quote |
| models | 1, or 0.9 when the same model writes and checks |

**0.9 and above** is accepted, **0.6 to 0.9** waits for review, **below 0.6** is dropped. A
conflict always waits for review, whatever its confidence: it is a real problem in the
documents, worth a person's look. With the same model writing and checking, a question with an
alternative gets 0.9 × 0.95 = 0.855 and waits for review too.

!!! note "Why the round-trip factor is 1, and the facts decide"
    The design scaled the factor with F1 (0.7 at F1 0.5 up to 1.0 at F1 1.0), and an answer
    under F1 0.5 disagreed. Both measured how an answer is worded, not whether it is right:
    on three short policies all 8 questions the scaling sent to review were right, and in B2
    the F1 floor alone dropped 72 of 100 human labels (a right one-sentence answer to "triplet
    oxygen" has F1 0.27) while catching none of the 200 corrupted ones. Since 0.16.3 the
    required facts decide, as whole words, and F1 0.5 decides only for a record with no fact
    that adds to its question.

Every written record carries `"validated": false` and a validation block:
`{"method": "auto", "confidence": 1.0, "checks": [...]}`. Only a person sets `validated`.
`require_validated="auto"` scores with the records a person validated and the auto ones at
0.9 or more; `"batch"` with validated ones and batches an audit accepted
(`{"method": "batch", "error_upper": 0.10 or less}`).

## Unanswerable questions

After the answerable questions, accepted ones are turned into near misses: the writing model
changes one detail ("laptop" → "tablet", "V2" → "V1"). A near miss is kept when:

1. it passes the question checks and differs from its source by at least one word;
2. the verifier, shown the 20 passages BM25 ranks best for it, says none answers it;
3. the verifier cannot answer it without documents.

The record gets `"answerable": false` and `provenance.variant_of`, the id of its source.

## Difficulty

Measured by code from the record and the passages:

$$D = 0.35\,g + 0.20\,h + 0.30\,d + 0.15\,r$$

| Term | Meaning |
|---|---|
| $g$, lexical gap | share of the question's content words that are not in the evidence |
| $h$, hops | (evidence passages − 1) / 2, at most 1 |
| $d$, distractors | other passages BM25 scores at least 90% as high as the gold one, among the top 50: min(count, 10) / 10 |
| $r$, reasoning | 0 for fact, numeric, procedural; 0.5 for conditional; 1 for multi-hop |

Below 0.30 is `easy`, up to 0.55 `medium`, above that `hard`. The record keeps `difficulty` and
`difficulty_score`, which the [analysis](analysis-reference.md) uses for slices.

## Your own questions

`golden_from_questions()` (`--verify`) keeps your wording. For each question it searches the
top 5 passages (BM25), and the writing model names the passage and quotes the words that answer
it. Code checks the quote, then the record goes through the same round trip as a generated
one. Your question may name its source or be short; the model's answer may not leak.

A question is never dropped: one that fails a check is written with `"decision": "review"` and
a `"note"` saying what to look at, such as "the quote is not in passage 2" or "round trip: the
verifier's answer differs". A question no passage answers is kept as unanswerable for review.
Questions answered right without documents are kept (they are yours) and tagged `parametric`.

## Outputs, cache and cost

| File | Content |
|---|---|
| `golden.json` | accepted records (and review ones with `include_review`), ids `g-0001`, ... (`q-0001`, ... for your questions) |
| `golden.candidates.jsonl` | every candidate with `decision`, `confidence`, `dropped_because`, the verifier's answers, tags, `note` and the `alternatives` counts |
| `golden.quality.json` | `wanted`, `written`, `candidates`, counts per decision, `yield`, `types`, `difficulty`, `short`, `drop_reasons`, `alternatives` (questions with one), `conflicts`, `calls`, `stopped` |

Every model reply is cached in `workspace/cache.sqlite` under a hash of the model and the
messages. A rerun costs no calls; a stopped run resumes. A candidate that is accepted but of a
type that already has enough is marked `surplus`; one with the wording or the evidence of a kept
question is dropped as a duplicate. With `workers` above 1, questions in one wave are written
before they know about each other, so the set can differ slightly from a run with 1 worker.

Prompts are versioned (`facts-1`, `write-2`, `evidence-1`, `rt-1`, `cb-1`, `nm-1`, `ans-2`, `alt-1`) and
the versions are stored in each record's `provenance`, so a set can be traced to the prompts that
made it.

## Review and audit

`review_golden(path)` (`rag-titan golden review FILE`) asks about every question no person has
validated; `audit_golden(path, size=100, seed=0)` (`rag-titan golden audit FILE`) about a
sample. Both take `ask` and `show` functions (default `input` and `print`), so a notebook or a
test can drive them.

| Result | The record gets |
|---|---|
| correct | `"validated": true`, `"validation": {"method": "human", "edited": false, "auto_confidence": ...}`; `decision` and `note` are removed |
| edited | the new `expected_answer` and `required_facts` (each fact must be in the answer), and `"edited": true` |
| wrong | moved to `<name>.rejected.jsonl` as `{"reason", "record"}` |
| in an accepted batch | `"validation": {"method": "batch", "batch", "error_upper", "sample", "errors", "confidence"}` |

The audit's pool is the questions the generator accepted (`method` auto, confidence 0.9 or
more) that no person validated and that are not waiting for review. The sample is drawn in
proportion to each `task_type` (largest remainders, at least one of each type) and shown in a
random order. The error bound is the Wilson 95% upper bound, computed on the questions checked
(quitting early decides on fewer). A batch is accepted at 10% or less (`trust.py`
`MAX_BATCH_ERROR`).

Each answer is written at once, through a temporary file and one rename, so the file is never
half-written; `<name>.original.json` is written once, before the first change.

## Cloud models

The writer is the model of your settings (`LLM_PROVIDER`, `LLM_MODEL`); the checker is
`verifier`, or `build_verifier_llm(settings, provider, model)` from `rag_titan.verifier_llm`
(the CLI's `--verifier-provider` and `--verifier-model`):

| Checker | Built with | Key and address |
|---|---|---|
| none | the writer checks itself | (confidence factor 0.9) |
| same provider, other model | `build_llm(settings, model)` | the writer's, `LLM_API_KEY` and `LLM_BASE_URL` included |
| another provider | that provider's client | only its own variable (`ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, ...) and its default address |

The last row is the safe one for a mixed setup: a key meant for the writer's gateway is never
sent to another company. `openai_compatible` has no fixed address, so it can only be the main
provider; `lmstudio` and `vllm` need `--verifier-model`. A model that stops answering (server
down, network, key refused) stops the run cleanly: what was finished is written, `stopped` says
why, and the same command resumes from the cache. The passages a cloud model checks are sent
to its provider.

## Benchmark B1

Does the generator write correct labels? B1 answers it on a corpus where the truth is known by
construction: 120 made-up product sheets ("The Nimbra K4 kettle comes with a warranty of 18
months.") rendered from a table of 960 facts, with 2 attributes left out of every sheet. Every
product, value and person is invented, so a model cannot know an answer from training. Since
0.16.3 it adds 30 catalog pages of short notes that repeat 240 sheet facts: half word for word,
half with the value changed ("lasts 37 hours" for 7), to test the alternatives check. Code
scores every accepted record against the table:

| Measured | Definition |
|---|---|
| answer precision | the expected answer holds every value of the fact its evidence points at |
| evidence precision | an evidence span covers a planted fact sentence and holds its values |
| unanswerable validity | the product asked about lacks the attribute, or does not exist |
| alternative recall | of the word-for-word copies of a record's fact, the share in its `alternative_evidence` |
| conflict recall | of the changed copies, the share in its `conflicting_evidence` |
| conflicts accepted | accepted records with a changed copy (each should wait for review) |

Run with `gemma3:4b` writing and `qwen3:4b` checking, 150 questions asked, 30 catalogs, seed 7:

| Result | Value | 95% lower bound | Target |
|---|---|---|---|
| answer precision | **116 / 116** | 96.8% | 97% or more |
| evidence precision | **116 / 116** | 96.8% | 99% or more |
| unanswerable validity | **21 / 21** (1 checked by hand) | 84.5% | 98% or more |
| questions waiting for review that are right | 20 / 20 | | |
| alternative recall | **24 / 25** (precision 24 / 25) | | 90% or more |
| conflict recall | **19 / 20** | | |
| conflicts accepted | **1** | | 0 |
| yield | 55%: 137 accepted, 20 waiting for review, of 251 candidates | | |

Accepted by type: fact 61, procedural 30, numeric 22, conditional 3, unanswerable 21. A first
run from an empty cache took 7.3 hours on a laptop (about 660 model calls; the alternatives
check judges 10 passages in one call, about a minute each for qwen3:4b); later runs reuse the
cache.

The first run of 0.16.3 found what these numbers needed: a required fact was found inside a
bigger number ("7 hours" in "37 hours"), facts that only repeat the question made any answer
agree, and qwen3:4b judged the passages in words instead of JSON 44% of the time, so 30 of 150
kept records were never checked for other passages. With whole-word facts, the "facts add"
check, the short JSON call and a review for an unread check, conflicts accepted went from 4 to
1 and alternative recall from 79% to 96%.

What these numbers do **not** show:

- **The one accepted conflict.** The checker named the wrong passage and changed the quote
  ("designed by Ida Marsh" for "designed by the engineer Ida Marsh"), so the copy was never
  checked. Review a sample: a person sees it in the documents.
- **Ambiguous questions.** "How do I reset the router?" names no product: 6 router sheets give
  6 answers, all are flagged as conflicts and it waits for review. That is the right outcome,
  but the scorer counts those 5 extra conflicts against precision (19 / 24).
- **Small samples.** 116 records only prove precision above 96.8% at 95% confidence, and 21
  unanswerable ones above 84.5%. The evidence target (99%) needs a larger run.
- **Incomplete answers.** On real documents, a question can miss an exception it does not ask
  about (a hotel limit of 150 euros, with 220 in three cities). The planted corpus has no
  exceptions, so B1 cannot measure this.

Run it yourself, with any models: `python tools/benchmarks/b1_run.py --size 150 --catalogs 30`
(needs a clone of the repository; it writes a `.b1.json` report beside the golden set).

## Benchmark B2

Does the checker accept labels people wrote, and reject wrong ones? B2 takes 100 answerable
questions of SQuAD 2.0 dev (Rajpurkar et al., 2018; CC BY-SA 4.0; downloaded on demand, never
committed), 3 per Wikipedia article at most. Each becomes a golden record: the first human
answer, as required fact the shortest answer within it that someone marked ("Adriatic" in "the
Adriatic"), and the paragraph as evidence. Each also gets two corrupted copies, 200 in all:

| Corruption | What changes | The checker should |
|---|---|---|
| answer swapped | the answer of another question of the same article, not in the paragraph | reject it |
| evidence moved | another paragraph of the article, without the answer, as evidence | reject it |

All 300 go through `verify_question()` with `qwen3:4b` checking and `keep_parametric=True`
(a question the model answers without the paragraph is tagged, not dropped):

| Result | Value | 95% lower bound | Target |
|---|---|---|---|
| corrupted rejected | **200 / 200** (100 swapped, 100 moved) | 98.1% | 95% or more |
| human labels accepted | **68 / 100** | | 90% or more |
| human labels accepted or waiting for review | 86 / 100 | | |
| confidence 0.9 or more that is a human label | 68 / 68 | 94.7% | |
| answered without the paragraph (tagged parametric) | 13 / 100 | | |

No wrong label was accepted, and no human label landed between 0.6 and 0.9. Of the 32 human
labels not accepted:

- **18 wait for review as conflicts.** SQuAD questions are written for one paragraph and often
  do not name their subject ("What is the size of the school's endowment?"), so another
  paragraph of the article answers something else: the North Sea for the Meuse, Aristotle for
  Newtonian mechanics. Some are real differences between paragraphs ($32 billion in 2011
  against $37.6 billion). In your own set, a question that does not name its subject is worth
  rewording anyway.
- **14 are dropped.** 8 for the form of the human answer: "Turing machines" for the
  verifier's "Turing machine", "74,000 (BP" cut inside a bracket, an answer already in its
  question ("Mercury" for a mercury vapor turbine); 3 times the verifier could not answer; 3
  times it answered something else from the paragraph.

So the accept line holds (everything at 0.9 or more was right, here and in B1), and the 90%
target is missed for reasons of SQuAD's question style, not wrong labels. The confidence
factors are still not fitted: every record scored 1, 0.95, 0.4 or 0, so B2 has nothing in
the middle to fit them to.

Run it yourself: `python tools/benchmarks/b2_run.py --size 100` (needs a clone of the
repository; it downloads SQuAD 2.0 dev, about 4 MB, into `.rag_titan_eval/b2/` and writes
`b2.json` there).
