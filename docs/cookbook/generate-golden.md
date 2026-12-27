# 8. Generate a golden set with a model

**Goal:** get a first golden set from your documents in minutes, with every label checked
by a second model, then review a sample before you trust it.
**Requirements:** `pip install rag-titan` (0.16.2 or later), [Ollama](https://ollama.com)
running, and two small models: `ollama pull gemma3:4b` (writes) and `ollama pull qwen3:4b`
(checks). Any provider of your [settings](../configuration.md) works the same way.

Writing [a golden set by hand](golden-set.md) is the gold standard, but it is slow. Here a
model writes questions from your documents and a **different** model checks each one. Only
questions that pass every check are written as accepted. They still start with
`"validated": false`: a person has not looked at them yet.

## What happens to each question

1. **Facts first.** The writing model lists facts from one passage, each with a quote. Code
   finds every quote in the document; a quote that is not there is dropped.
2. **A question from the facts only.** The model writes a question, an expected answer and the
   required facts. Code checks the wording: a real question, no "according to the passage",
   not starting with "it", the answer made of the evidence's words, the required facts copied
   from the answer.
3. **Round trip.** The checking model answers the question from the evidence alone. Its
   answer must hold every required fact.
4. **Closed book.** The checking model answers **without** the evidence. If it gets it right,
   the question tests memory, not your documents, and is dropped.
5. **Unanswerable questions.** An accepted question gets one detail changed ("laptop" →
   "tablet"). It is kept only if none of the 20 best-matching passages answers it, and the
   checking model cannot answer it without documents either.

Each check that passes, and each factor below, sets a **confidence**: 0.9 and above is
accepted, 0.6 to 0.9 waits for review, and anything lower is dropped. See the
[reference](../golden-generation.md#confidence) for the factors.

## 1. Generate

Put your documents in a folder. To follow along exactly, download the three short company
policies of this recipe (travel, laptops and phones, leave; about 170 words each). The ZIP
unzips into a `docs/` folder:

[Download the example policies](../assets/cookbook/generate/policies.zip){ .md-button }

Then generate 12 questions:

```bash
export LLM_PROVIDER=ollama LLM_MODEL=gemma3:4b
rag-titan golden --files docs/ --size 12 --verifier-model qwen3:4b
```

```text
Golden set: 8 questions from 3 documents (yield 38% of 21 candidates)
  accepted 8 · waiting for review 0 · dropped 13
  types: fact 3, numeric 2, conditional 1, unanswerable 2
  difficulty: easy 6
  short of the plan: fact 2, procedural 2
  dropped because: round trip 4, code checks 8, a passage answers it 1
  model calls: gemma3:4b 22 (cached 9), qwen3:4b 21 (cached 1)
Written: golden.json (and its .candidates.jsonl and .quality.json)
Not checked by a person yet: review a sample before you trust the scores.
```

Recorded from a real run on a laptop (2.8 minutes). Models do not answer the same way twice,
so your questions and numbers will differ.

**Asked for 12, got 8.** Most candidates fail a check, and that is the point: a question that
cannot be verified is not written. "Short of the plan" says which types are missing. Ask for
more (`--size 20`) or add documents; small 4B models drop more than large ones.

## 2. Read what was written

Three files are written side by side:

| File | What is in it |
|---|---|
| `golden.json` | the accepted questions, ready for [`evaluate_any()`](any-rag.md) and `check_golden()` |
| `golden.candidates.jsonl` | every candidate, one per line, with its decision and why it was dropped |
| `golden.quality.json` | the numbers of the summary: yield, types, difficulty, drop reasons, calls |

One accepted question from the run:

```json
{
  "id": "g-0004",
  "question": "How many hours do you have to report a lost laptop?",
  "expected_answer": "You have 24 hours to report a lost laptop to the IT help desk.",
  "required_facts": ["24 hours"],
  "expected_evidence": [{"doc_id": "equipment.md", "start": 298, "end": 375,
    "quote": "A lost or stolen laptop must be reported to the IT help desk within 24 hours."}],
  "answerable": true,
  "task_type": "numeric",
  "validated": false,
  "provenance": {"generator": "gemma3:4b", "verifier": "qwen3:4b",
                 "prompts": {"write": "write-2", "round_trip": "rt-1", "...": "..."}},
  "difficulty": "easy",
  "difficulty_score": 0.087,
  "validation": {"method": "auto", "confidence": 1.0,
                 "checks": ["quote", "code_checks", "round_trip", "closed_book", "type"]}
}
```

The evidence is an offset span with its quote, so `check_golden()` can confirm it is still in
the document. `provenance` records the models and prompt versions, and `validation` says it was
checked by models, not by a person. The unanswerable question made from it points back to it:

```json
{"id": "g-0008", "question": "How many hours do you have to report a lost tablet?",
 "answerable": false, "task_type": "unanswerable", "validated": false,
 "provenance": {"variant_of": "g-0004", "...": "..."}}
```

A dropped candidate, from `golden.candidates.jsonl`:

```json
{"passage": "equipment.md@0-941", "requested_type": "fact", "decision": "drop",
 "dropped_because": "round trip: the verifier's answer differs (facts 33%, F1 0.64)",
 "round_trip": "A new employee gets a laptop on their first day of work."}
```

## 3. Review a sample

!!! warning "Accepted is not the same as correct"
    In this run 7 of the 8 accepted questions were right on review. One was incomplete:

    ```json
    {"id": "g-0002", "question": "What is the maximum price a hotel room can cost?",
     "expected_answer": "Hotel rooms must cost less than 150 euros per night.",
     "required_facts": ["150 euros"]}
    ```

    The travel policy allows 220 euros in London, Paris and New York. The checks cannot see
    an exception the question does not ask about. Fix it (ask "outside London, Paris and New
    York", or add the exception to the answer), then set `"validated": true`.

Review the questions in the terminal, one at a time:

```bash
rag-titan golden review golden.json
```

```text
[4/8] g-0004  numeric · easy · confidence 1.00
  Question: How many hours do you have to report a lost laptop?
  Answer:   You have 24 hours to report a lost laptop to the IT help desk.
  Facts:    24 hours
  Evidence: equipment.md@298-375 'A lost or stolen laptop must be reported to the IT help desk within 24 hours.'
  Is the answer right, complete, and backed by the evidence?
  (c) correct  (w) wrong  (e) edit  (s) skip  (q) quit:
```

For each, ask: does the quote prove the answer, is the answer complete, would a user ask this?

| Key | Does |
|---|---|
| `c` | marks it `"validated": true`, `{"method": "human"}` |
| `w` | asks why, and moves it to `golden.rejected.jsonl` with the reason |
| `e` | asks for a new answer and required facts (Enter keeps each), then validates it |
| `s` / `q` | skips it / stops |

Every answer is saved at once, and `golden.original.json` keeps the first version: quit any
time, and the same command goes on with what is left. A question waiting for review shows
why ("Look at: conflict: ..."), and its other passages.

**A large set: audit a sample.** Checking 500 questions takes a day; checking 100 takes an
hour. An audit draws a random sample within each question type, and you mark each one right
or wrong:

```bash
rag-titan golden audit golden.json --size 100
```

With 2 wrong out of 100, on a batch of 480 accepted questions, the audit ends with:

```text
Audit: 100 checked, 2 wrong: the error rate of the batch is at most 7.0% (95% confidence).
Accepted (10% or less): 380 questions marked as batch 'audit-20261227-101500'; evaluate with require_validated="batch".
```

| Checked | Wrong | The error rate is at most |
|---|---|---|
| 50 | 0 | 7.1% |
| 100 | 0 | 3.7% |
| 100 | 3 | 8.5% |
| 200 | 4 | 5.0% |

At 10% or less, every question the generator accepted gets
`{"method": "batch", "error_upper": ...}`, and `require_validated="batch"` uses them. The
questions you checked are validated (or rejected), as in a review. Over 10%, nothing else
changes: review them, or fix what was wrong and generate again. Questions waiting for review
are never part of a batch: they need a person each. Then check the file:

```python
from pathlib import Path
from rag_titan.evaluation import check_golden

docs = {p.name: p.read_text(encoding="utf-8") for p in Path("docs").glob("*.md")}
result = check_golden("golden.json", docs)
print(result["problems"], result["ready"])
```

```text
[] False
```

No problems: every quote is in its document at its offsets. `ready` turns `True` once every
question is validated. You can evaluate before that: [`evaluate_any()`](any-rag.md) accepts the
file as it is, and its summary reminds you the labels are not checked by a person yet. To use
only what passed the generator's checks, pass `require_validated="auto"` (or
`--require-validated auto`): questions you validated and accepted ones (confidence 0.9 or
more) are used, and anything else stops the run with its id.

## 4. Check questions you already have

Real questions from users are better than invented ones. With `--verify`, rag-titan keeps your
wording and only finds and checks the evidence:

```bash
rag-titan golden --files docs/ --questions questions.txt --verify \
    --verifier-model qwen3:4b --output mine.json
```

```text
4 questions: accepted 0 · waiting for review 4
  q-0001 review: round trip: the verifier's answer differs (facts 67%, F1 0.67): check the answer and its required facts
  q-0002 review: round trip: the verifier's answer differs (facts 33%, F1 0.41): check the answer and its required facts
  q-0003 review: code checks: the answer refers to its source ("the passage")
  q-0004 review: no passage answers it: check it is not in the documents
Written: mine.json
```

Your questions are never dropped. Each one that fails a check is written for review, with a
`"note"` that says what to look at. In this run:

- **q-0001** "How much is the daily meal allowance?" found the right quote, but listed
  "every traveller" as a required fact; the checking model's answer left it out. Remove that fact.
- **q-0002** "Can I fly business class on a four-hour flight?" quoted the business-class rule
  instead of the economy rule that answers it: replace the evidence.
- **q-0003** has the right answer with "according to the passage" at the end: delete those words.
- **q-0004** "Is there a monthly gym allowance?": no passage answers it, so it is kept as
  unanswerable. Confirm the documents really say nothing about it.

## 5. Rerun, resume and limit the cost

Every model reply is stored in `.rag_titan_eval/cache.sqlite`. Running the same command again
costs nothing and gives the same set:

```text
  model calls: gemma3:4b 0 (cached 31), qwen3:4b 0 (cached 22)
Written: golden-v2.json (and its .candidates.jsonl and .quality.json)
```

The new file is `golden-v2.json`: an existing golden set is never overwritten. A run that was
stopped resumes where it was. To cap the cost, `--max-calls 200` stops after 200 real calls to
each model and still writes a valid set of what was finished. If a model stops answering
(Ollama crashes, the network drops, a key is refused), the run stops the same way, and
`stopped` in `golden.quality.json` says why; run the same command again to go on.

| Option | Meaning |
|---|---|
| `--size` | how many questions to aim for |
| `--verifier-model` | the checking model (default: the writing model, which costs a 0.9 factor) |
| `--verifier-provider` | the checking model's provider (default: the writing model's) |
| `--workers` | model calls at the same time (default 1) |
| `--max-calls` | the most real calls to each model |
| `--seed` | the same seed, cache and workers give the same set |
| `--include-review` | also write the questions waiting for review, each with `"decision"` |
| `--keep-parametric` | keep questions the checking model answers without documents |
| `review FILE` | a person checks each question in the terminal |
| `audit FILE --size N --seed S` | a person checks a sample of N (default 100); a good one accepts the batch |
| `--workspace` | the folder of the cache (default `.rag_titan_eval`) |

The same from Python:

```python
from rag_titan.evaluation import generate_golden
from rag_titan.llm import OllamaLLM

result = generate_golden(files=["docs/"], size=12, llm=OllamaLLM("gemma3:4b"),
                         verifier=OllamaLLM("qwen3:4b"))
print(result["quality"]["yield"], len(result["questions"]), len(result["review"]))
```

## 6. Use cloud models

A checker from another company catches more mistakes than a second local model, and it only
checks, so it costs little. Three ways to use one:

```bash
# a. both models in the cloud: the writer comes from your settings
export LLM_PROVIDER=anthropic ANTHROPIC_API_KEY=...
rag-titan golden --files docs/ --size 12 --verifier-model claude-sonnet-5-6

# b. a free local writer, a cloud checker
export OPENAI_API_KEY=...
rag-titan golden --files docs/ --size 12 --verifier-provider openai --verifier-model gpt-5-mini

# c. Ollama's cloud models: nothing new, Ollama serves them like local ones
rag-titan golden --files docs/ --size 12 --verifier-model gpt-oss:120b-cloud
```

With `--verifier-provider`, the checker reads only its own provider's key variable
(`ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `GEMINI_API_KEY`, `OPENROUTER_API_KEY`, `HF_TOKEN`) and
uses its usual address. `LLM_API_KEY` and `LLM_BASE_URL` belong to the writer and are never sent
to the checker's service. A missing key stops the run before the first call, with the name of
the variable to set. Without `--verifier-model`, the provider's default model is used.

!!! warning "Your documents go to the provider"
    A cloud model reads the passages it checks. Use one only for documents you may send to that
    company. `--max-calls` caps the cost, and the cache means a rerun is not paid twice.

From Python, any two models work:

```python
from rag_titan import get_settings
from rag_titan.evaluation import generate_golden
from rag_titan.llm import OllamaLLM
from rag_titan.verifier_llm import build_verifier_llm

checker = build_verifier_llm(get_settings(), provider="anthropic")   # ANTHROPIC_API_KEY only
result = generate_golden(files=["docs/"], size=12, llm=OllamaLLM("gemma3:4b"), verifier=checker)
```

## How good are the labels?

The generator is tested on a corpus where the truth is known by construction: 120 made-up
product sheets rendered from a table of 960 facts ([benchmark B1](../golden-generation.md#benchmark-b1)).
With gemma3:4b writing and qwen3:4b checking, every accepted label so far was right. The
reference has the numbers, and what they do not yet show.

**Next:** [evaluate your RAG with the set](any-rag.md), then
[find where it fails](weakness-map.md).
