# 8. Generate a golden set with a model

**Goal:** get a first golden set from your documents in minutes, with every label checked
by a second model, then review a sample before you trust it.
**Requirements:** `pip install rag-titan` (0.16.4 or later), [Ollama](https://ollama.com)
running, and two small models: `ollama pull gemma3:4b` (writes) and `ollama pull qwen3:4b`
(checks). Any provider of your [settings](../configuration.md) works the same way.

Writing [a golden set by hand](golden-set.md) is the gold standard, but it is slow. Here a
model writes questions from your documents and a **different** model checks each one. Only
questions that pass every check are written as accepted. They still start with
`"validated": false`: a person has not looked at them yet.

## Quick start: a golden set in 3 steps

![How rag-titan makes golden data: gemma3:4b writes 32 candidate questions from 3 documents, qwen3:4b and code checks drop 23, golden.json keeps 8, two blind judges mark 6 pass and 2 fix, a person reviews, then rag-titan evaluate uses only judged records](../assets/images/golden-flow.svg)

The picture is this recipe's real run. The 3 steps below give you `golden.json` (steps 1 and 2
of the picture); [section 7](#7-let-two-other-models-judge-the-set) adds the judges.

**1. Install** rag-titan and two small models:

```bash
pip install rag-titan
ollama pull gemma3:4b
ollama pull qwen3:4b
```

**2. Put your documents in a folder** called `docs/`. To try it first, download three short
example policies:

[Download the example policies](../assets/cookbook/generate/policies.zip){ .md-button }

The ZIP also holds `make_golden.py` and the model replies of the run shown below, so your
first run replays them in a few seconds and prints exactly the same output. To ask the
models yourself, delete the `.rag_titan_eval` folder.

**3. Generate**, with one command or a few lines of Python:

=== "Command line"

    ![rag-titan golden writes and checks questions from three policy documents, then golden.json shows the first question, its answer and the evidence quote](../assets/images/eval-terminal/golden-cli.svg)

    ```bash
    export LLM_PROVIDER=ollama LLM_MODEL=gemma3:4b
    rag-titan golden --files docs/ --size 12 --verifier-model qwen3:4b
    ```

=== "Python"

    ![A Python script calls generate_golden on three policy documents and prints the first accepted question, its answer and the evidence quote](../assets/images/eval-terminal/golden-python.svg)

    ```python
    from rag_titan.evaluation import generate_golden
    from rag_titan.llm import OllamaLLM

    result = generate_golden(
        files=["docs/"],                  # your documents
        size=12,                          # how many questions you want
        llm=OllamaLLM("gemma3:4b"),       # writes the questions
        verifier=OllamaLLM("qwen3:4b"),   # checks every one
    )

    first = result["questions"][0]
    print("First question:", first["question"])
    print("Answer:", first["expected_answer"])
    print("Evidence:", first["expected_evidence"][0]["quote"])
    ```

**You get `golden.json`:** every question with its expected answer and the quote from your
documents that proves it. Questions the checker was unsure about are left out: they wait in
`golden.candidates.jsonl` (add `--include-review` to have them in the file). Before you trust
the set, [look at a sample](#3-review-a-sample). On your own documents, or once the recorded
replies are deleted, the questions differ: models never answer the same way twice.

The rest of this page explains each step in detail.

## What happens to each question

1. **Facts first.** The writing model lists facts from one passage, each with a quote. Code
   finds every quote in the document; a quote that is not there is dropped.
2. **A question from the facts only.** The model writes a question, an expected answer and the
   required facts. Code checks the wording: a real question, no "according to the passage",
   not starting with "it", the answer made of the evidence's words, the required facts copied
   from the answer and saying more than the question does.
3. **Round trip.** The checking model answers the question from the evidence alone. Its
   answer must hold every required fact, as whole words ("7 hours" is not "37 hours").
4. **Closed book.** The checking model answers **without** the evidence. If it gets it right,
   the question tests memory, not your documents, and is dropped.
5. **Other passages.** The checking model reads the 10 best-matching other passages. One that
   gives the same answer is kept as an alternative, so a RAG that finds it is not scored as
   wrong. One that gives a **different** answer is a conflict: your documents contradict each
   other, and the question waits for a person.
6. **Unanswerable questions.** An accepted question gets one detail changed ("laptop" →
   "tablet"). It is kept only if none of the 20 best-matching passages answers it, and the
   checking model cannot answer it without documents either.
7. **Questions on several passages.** Comparison, multi-hop and summary questions need two or
   more passages that name the same thing: a product, a person, a code. Each passage must give
   part of the answer; a multi-hop question must need both. Documents with too few such links
   get one-passage questions instead, and the summary says so.
8. **Rewrites.** Accepted questions are reworded, with the same answer and evidence: in other
   words (paraphrase), as search keywords, or typed in a hurry with a typo. Your RAG is then
   tested on the wording too.

Each check that passes, and each factor below, sets a **confidence**: 0.9 and above is
accepted, 0.6 to 0.9 waits for review, and anything lower is dropped. See the
[reference](../golden-generation.md#confidence) for the factors.

## 1. Generate

Put your documents in a folder. To follow along exactly, download the three short company
policies of this recipe (travel, laptops and phones, leave; about 170 words each). The ZIP
unzips into a `docs/` folder, `make_golden.py` and the recorded replies in `.rag_titan_eval/`:

[Download the example policies](../assets/cookbook/generate/policies.zip){ .md-button }

Then generate 12 questions:

```bash
export LLM_PROVIDER=ollama LLM_MODEL=gemma3:4b
rag-titan golden --files docs/ --size 12 --verifier-model qwen3:4b
```

```text
Golden set: 8 questions from 3 documents (yield 12% of 32 candidates)
  accepted 4 · waiting for review 1 · dropped 23
  types: numeric 2, fact 5, unanswerable 1
  styles: natural 4, paraphrase 2, keyword 1, noisy 1
  difficulty: easy 5, hard 1, medium 1
  rebalanced: 2 top-up rounds for short types · 1 easy questions reworded to be harder
  difficulty short of the 30/40/30 target: medium 2, hard 1 (some documents only have easy questions)
  short of the plan: fact 1, procedural 2, conditional 1
  too few linked passages, written as one-passage questions: comparison 1, multi_hop 1
  dropped because: closed book 4, round trip 10, no unused fact of this kind in the passage 6, code checks 3
  also answered by other passages: 0 · conflicts (waiting for review): 1
  model calls: gemma3:4b 0 (cached 44), qwen3:4b 0 (cached 47)
Written: golden.json (and its .candidates.jsonl and .quality.json)
Not checked by a person yet: review a sample before you trust the scores.
```

Recorded from a real run on a laptop (5.9 minutes, 22 real calls to gemma3:4b and 28 to
qwen3:4b). The output above is the free replay of its recorded replies, which counts every
reply as cached: the same thing you see when you run the command in the unzipped folder.
Delete `.rag_titan_eval` to ask the models yourself; they do not answer the same way twice,
so your questions and numbers will differ.

**Asked for 12, got 8.** 4 written questions were accepted, and 4 rewrites of them make up the
styles: 2 in other words, 1 as keywords, 1 with a typo. Most candidates fail a check, and that is
the point: a question that cannot be verified is not written. Here the three policies are short,
so "no unused fact of this kind" ends 6 candidates: the top-up rounds ran out of facts to ask
about. "Short of the plan" says which types are missing. Ask for more (`--size 20`) or add
documents; small 4B models drop more than large ones.

**No comparison or multi-hop question.** The policies are about different things: travel,
laptops, leave. They share no name or code that would link two passages, so the comparison and
multi-hop questions of the plan were written as one-passage questions. On documents that name
the same products, people or systems, they appear. To ask for them only, or to drop the
rewrites, see [choose the questions](#choose-the-questions).

**Say what to test.** A [brief](../golden-brief.md) tells the writer who asks, which topics
matter most and what to leave out: `rag-titan golden brief --files docs/` writes one to edit,
then add `--brief golden-brief.md` to the command above.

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
  "id": "g-0001",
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
  "hops": 1,
  "difficulty": "easy",
  "difficulty_score": 0.087,
  "validation": {"method": "auto", "confidence": 1.0,
                 "checks": ["quote", "code_checks", "round_trip", "closed_book",
                            "alternatives", "type"]},
  "style": "natural"
}
```

The evidence is an offset span with its quote, so `check_golden()` can confirm it is still in
the document. `provenance` records the models and prompt versions, and `validation` says it was
checked by models, not by a person. No other passage of these three policies answers it; if
one did, the record would list it in `alternative_evidence` (or `conflicting_evidence`). The
unanswerable question made from it, and its rewrites, point back to it:

```json
{"id": "g-0005", "question": "How many hours do you have to report a lost tablet?",
 "answerable": false, "task_type": "unanswerable", "validated": false,
 "provenance": {"variant_of": "g-0001", "...": "..."}}
{"id": "g-0006", "question": "Within what timeframe must a missing computer be declared?",
 "expected_answer": "You have 24 hours to report a lost laptop to the IT help desk.",
 "required_facts": ["24 hours"], "style": "paraphrase", "difficulty": "easy",
 "provenance": {"variant_of": "g-0001", "rewrite": "paraphrase", "...": "..."}}
```

The paraphrase keeps the answer and the evidence and changes the words: "missing computer" and
"declared" are not in the quote, which is what makes it harder for a search. A dropped
candidate, from `golden.candidates.jsonl`:

```json
{"passage": "equipment.md@0-941", "requested_type": "procedural", "decision": "drop",
 "dropped_because": "closed book: answered without the documents",
 "round_trip": "When a laptop is lost or stolen, the IT help desk locks the device remotely.",
 "closed_book": "When a laptop is lost or stolen, the IT help desk typically remotely locks the device ..."}
```

The checking model knew the answer without the policy: a question like this tests what a model
already knows, not your documents, so it is dropped.

## 3. Review a sample

!!! warning "Accepted is not the same as correct"
    In this run 6 of the 8 accepted questions were right on review. One was incomplete, and its
    keyword rewrite with it:

    ```json
    {"id": "g-0004", "question": "What steps must be taken prior to scheduling a professional journey?",
     "expected_answer": "A written approval from your team lead is required before booking any business trip.",
     "required_facts": ["written approval", "team lead"],
     "provenance": {"hardened_from": "What is needed before booking a business trip?", "...": "..."}}
    ```

    Trips abroad also need the approval of the finance office. The checks cannot see a rule
    the question does not ask about. Fix it (ask about a trip at home, or add the finance
    office to the answer), then set `"validated": true`. Its rewrite g-0008 (`steps taken prior
    scheduling professional`) has the same answer: fix it too, or delete it, since it does not
    say what the trip is. The question was reworded to be harder from an easy one (see
    `hardened_from`); rewording does not change what it asks.

    The question waiting for review, "How long does it take to get approval for a trip
    abroad?" (three working days), is right. The checker took the leave policy's "your team
    lead approves within five working days" for a contradiction: another rule, not a conflict.
    Run with `--include-review` to have it in the file, then mark it correct.

Review the questions in the terminal, one at a time:

```bash
rag-titan golden review golden.json
```

```text
[1/8] g-0001  numeric · easy · confidence 1.00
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
wording and only finds and checks the evidence. `questions.txt` has one question per line:

```text
How much is the daily meal allowance?
Can I fly business class on a four-hour flight?
How many days of paid leave do full-time employees get?
Is there a monthly gym allowance?
```

```bash
rag-titan golden --files docs/ --questions questions.txt --verify \
    --verifier-model qwen3:4b --output mine.json
```

```text
4 questions: accepted 1 · waiting for review 3
  q-0002 review: round trip: the verifier's answer differs (facts 0%, F1 0.48): check the answer and its required facts
  q-0003 review: code checks: the answer refers to its source ("the passage")
  q-0004 review: no passage answers it: check it is not in the documents
Written: mine.json
```

Your questions are never dropped. Each one that fails a check is written for review, with a
`"note"` that says what to look at. In this run:

- **q-0001** "How much is the daily meal allowance?" passed every check: 40 euros, with its
  quote.
- **q-0002** "Can I fly business class on a four-hour flight?" answered with the business-class
  rule ("allowed for flights of six hours or longer") instead of saying no: economy class is
  required under six hours. Rewrite the answer; the evidence already holds both rules.
- **q-0003** has the right answer with "according to the passage" at the end: delete those words.
- **q-0004** "Is there a monthly gym allowance?": no passage answers it, so it is kept as
  unanswerable. Confirm the documents really say nothing about it.

## 5. Rerun, resume and limit the cost

Every model reply is stored in `.rag_titan_eval/cache.sqlite`. Running the same command again
costs nothing and gives the same set:

```text
  model calls: gemma3:4b 0 (cached 44), qwen3:4b 0 (cached 47)
Written: golden-v2.json (and its .candidates.jsonl and .quality.json)
```

The new file is `golden-v2.json`: an existing golden set is never overwritten. A run that was
stopped resumes where it was. To cap the cost, `--max-calls 200` stops after 200 real calls to
each model and still writes a valid set of what was finished. If a model stops answering
(Ollama crashes, the network drops, a key is refused), the run stops the same way, and
`stopped` in `golden.quality.json` says why; run the same command again to go on.

| Option | Meaning |
|---|---|
| `--size` | how many questions to aim for, rewrites included |
| `--mix` | shares of the question types, e.g. `fact=3,multi_hop=2` |
| `--styles` | shares of the wordings, e.g. `natural=7,keyword=3`, or `none` |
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

### Choose the questions

`--mix` sets the shares of the question types and `--styles` the shares of the wordings. The
numbers are shares, not counts:

```bash
# only questions that need two passages, half comparisons and half multi-hop
rag-titan golden --files docs/ --size 20 --mix comparison=1,multi_hop=1 --verifier-model qwen3:4b
# written questions only, no rewrites
rag-titan golden --files docs/ --size 20 --styles none --verifier-model qwen3:4b
```

The defaults are fact 30, procedural 15, multi-hop 15, numeric 10, comparison 10,
unanswerable 10, conditional 5 and summary 5 (see [the plan](../golden-generation.md#the-plan)),
and natural 70, paraphrase 15, keyword 10, noisy 5. A small 4B writer rarely gets a linked
question through the checks: in [B1](../golden-generation.md#b1-with-questions-on-several-passages-0164)
gemma3:4b wrote none in 18 tries, and gemma4 was the smallest model that did. Review every
multi-hop question before you use it.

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

## 7. Let two other models judge the set

The checker looked at each question once, while it was written. The
[golden judge](../golden-judge.md) (rag-titan 0.16.5 or later) checks the finished set again
with two other models, blind to each other, and code checks every quote they give:

```bash
ollama pull gemma4:latest
rag-titan golden judge golden.json --files docs/
```

![Two blind judges check the 8 questions; a rerun calls no model; --check confirms every verdict is up to date](../assets/images/eval-terminal/golden-judge.svg)

On the 8 questions above it passed 6 and marked 2 "fix". Both are real: their answer says a
business trip needs the team lead's approval, and leaves out that **trips abroad also need the
finance office**. qwen3:4b had accepted them.

`rag-titan golden review golden.json` then shows the unsure and fix records first, with the
judge's reasons, and `--require-validated judged` scores with the records it passed. The ZIP
holds this run's replies too, but they replay only for the exact `gemma4:latest` and
`gemma3:4b` builds that were recorded; with other builds the models really run (about 4
minutes on a laptop).

## 8. All in one command

With rag-titan 0.16.6 or later, one command writes the set and judges it:

```bash
rag-titan golden --files docs/ --size 12 --verifier-model qwen3:4b --judge
```

![One command writes the golden set with gemma3:4b and qwen3:4b, then gemma4 and gemma3 judge it: pass 6, fix 2](../assets/images/eval-terminal/golden-one-command.svg)

And one command goes from your documents to your RAG's score:

```bash
rag-titan evaluate --files docs/ --auto --judge
```

![rag-titan evaluate --auto: golden.json is used again or written, the documents are compared with its fingerprints, two models judge it, it says what it trusts and scores the RAG](../assets/images/auto-flow.svg)

It uses `golden.json` when it is there and writes it when it is not (`--size`, default 50).
With `--judge` the two judges check it, then it says what it trusts and scores your RAG on
those questions only. On this recipe's documents it prints:

```text
The documents are the ones golden.json was written from.
8 questions: 0 checked by a person, 6 passed the judge, 2 to fix, 0 unsure, 8 accepted by the generator; scored on 6 (level judged).
Review the others: rag-titan golden review golden.json
```

followed by the report of [recipe 7](weakness-map.md). Run it again and nothing but your RAG
calls a model: the set and its verdicts come from the cache. If a policy changes, it names
the document (`Warning: the documents changed since golden.json was written: changed
leave.md.`); `--regenerate` writes `golden-v2.json` and uses it. See the
[command line](../cli.md#from-documents-to-a-score-in-one-command) for every option.

## 9. Is the set good enough? Score it, mark critical questions, split it

With rag-titan 0.16.7 or later, code tells you whether the set is good enough to trust a score
made with it, with no model:

```bash
rag-titan golden score golden.json --files docs/ --brief golden-brief.md
rag-titan golden critical golden.json --from-risks --brief golden-brief.md
rag-titan golden split golden.json
```

![The three commands on this recipe's judged set: a score of 57/100 with what to add, one critical question from the brief's Risks, and a split into 6 to tune and 3 to test](../assets/images/eval-terminal/golden-score.svg)

The 8 questions score 57/100: the answer keys are complete (E 100) and the judge passed 6 of
8 (V 75), but they are of two types only (C 25) and most slices have fewer than 5 questions
(S 33). Asking for 12 questions makes a set to learn with; for a release decision, write more
(`--size 50`) and score again. The question on the brief's "Wrong deadlines" is now critical,
and `rag-titan evaluate ... --fail-on-critical` stops a release when it fails. See
[Score your golden set](../golden-score.md).

## 10. Richer answer keys: suggest, sizes, distractors, new tests from a report

With rag-titan 0.16.8 or later, each answer key can be exact, and the set can test what it could
not before:

```bash
rag-titan golden suggest golden.json                       # gemma4 suggests answer keys
rag-titan golden review golden.json --by "Asha"            # you accept all, some or none
rag-titan golden sizes golden.json --files docs/
rag-titan golden distractors golden.json --files docs/
rag-titan golden from-report golden.json --report rag_report.json --files docs/
```

![The four commands on this recipe's judged set: answer keys suggested for 7 of 7 questions, 7 short evidences, distractors for 4 of 7 questions, and one near miss from a real report's 3 failed questions](../assets/images/eval-terminal/golden-keys.svg)

gemma4 suggested keys for all 7 answerable questions: good ones ("one day" for "24 hours", never
"48 hours") and wrong ones ("manager" for "team lead"), which is why a person accepts them. All 7
evidences are one short sentence, so add questions over a list or two paragraphs to test
chunking. Look-alikes were found for 4 questions, and the built-in RAG ranked the right passage
above them every time. A real evaluation of the set failed 3 questions: `from-report` wrote one
near miss ("... prior to scheduling a personal journey?") and said why it dropped the other
drafts. See [Richer answer keys](../golden-answer-keys.md).

## How good are the labels?

Two benchmarks test the generator. [B1](../golden-generation.md#benchmark-b1) uses 120 made-up
product sheets where the truth is known by construction, plus catalog pages that copy some facts
and change others. With gemma3:4b writing and qwen3:4b checking, all 116 accepted answerable
labels were right, and 19 of 20 changed copies were caught as conflicts. In 0.16.4, with
gemma4 writing and 40 pages about the products' designers added, all 114 accepted labels
were right again, and so were all 10 comparisons and all 45 rewrites; multi-hop questions are
not ready to trust yet (1 accepted, and it was wrong).
[B2](../golden-generation.md#benchmark-b2) gives the checker 100 labels people wrote (SQuAD 2.0)
and 200 corrupted ones: it rejected all 200 corrupted, accepted 68 human ones and sent 18 more
to review. The reference has the numbers, and what they do not show.
[B3](../golden-judge.md#how-accurate-is-it) tests the golden judge: it caught 69 of 72
planted errors and passed 70 of 75 right records.

**Next:** [evaluate your RAG with the set](any-rag.md), then
[find where it fails](weakness-map.md).
