# Judge your golden set

Your evaluation is only as good as its golden questions. If an expected answer is wrong or
leaves something out, a right RAG answer is scored as wrong. `rag-titan golden judge` checks
**the golden records themselves**: the question, the expected answer and its evidence. It
never looks at your RAG's answers.

```bash
rag-titan golden judge golden.json --files docs/
```

![Two blind judges check recipe 8's golden set; a rerun calls no model; --check confirms every verdict is up to date](assets/images/eval-terminal/golden-judge.svg)

The terminal replays a **real run**: local `gemma4:latest` and `gemma3:4b` judge the 8
questions of [recipe 8](cookbook/generate-golden.md). It prints:

```text
Golden judge: 8 records (8 judged now, 0 unchanged)
  pass 6 · fix 2 · unsure 0
  decided by: code 22 · judges 33 · adjudicator 9
  problems: completeness 2 · correctness 1 · evidence_fit 1 · single_answer 1
...
  models: judge gemma4:latest@eb2177adf764, reviewer gemma3:4b@68ceab7e468a, adjudicator = judge
...
  Warning: the reviewer gemma3:4b also wrote 8 of these records: a model is kind to its own work; another model checks better
Next: rag-titan golden review golden.json  (unsure and fix come first)
```

Both records marked "fix" are real mistakes. They ask what to do before a business trip, and
the expected answer leaves out that **trips abroad also need the finance office's approval**.
The model that checked them while writing (qwen3:4b) had let them through.

The run then ends with the set's score, by code (rag-titan 0.16.7 or later): is it good
enough to trust a score made with it? See [Score your golden set](golden-score.md).

## How a record is judged

![How the golden judge checks a record: code checks first, then judge A (gemma4:latest) and judge B (gemma3:4b) label it blind from the same message; code compares them, an adjudicator settles what they disagree on, and each record ends pass, fix or unsure](assets/images/judge-flow.svg)

The counts are from the run above: of the checks on recipe 8's records, code decided 22, the
two judges agreed on 33 and the adjudicator settled 9.

1. **Code first.** Code decides what it can be sure of, with no model. A number that isn't in
   the evidence, a quote that isn't in the documents and evidence under the brief's Skip all
   fail at once.
2. **Two blind judges.** The judge (A) and the reviewer (B) get the same message, and neither
   sees the other's labels. A judge only **labels**: is each claim supported, is each required
   fact in the evidence, does any passage answer the question. It quotes the words that prove
   each label, and code checks every quote word for word, refusing any it can't find.
3. **Code scores.** Code turns the labels into a score per check; a judge never gives a score.
4. **The adjudicator** decides only the checks A and B disagree on, with proof. A decision
   without real proof becomes **unsure**: a person decides.

Each record ends with one status:

| Status | Means | What to do |
|---|---|---|
| `pass` | every check passed | nothing |
| `fix` | at least one check failed; the reasons say what is wrong | fix the record in `golden review` |
| `unsure` | the models could not settle a check | a person decides in `golden review` |

`unsure` is never `pass`.

## The 8 checks

| Check | Fails when |
|---|---|
| correctness | the expected answer is wrong, or doesn't answer the question |
| faithfulness | a claim of the answer is not in the evidence |
| completeness | the answer leaves out a step, number, name or condition the question asks for |
| evidence_fit | the evidence quotes alone don't prove the answer |
| single_answer | the documents give a different answer elsewhere |
| answerable | the record says "unanswerable" but a passage answers it, or the other way round |
| clear_question | a person couldn't tell what is asked without the documents ("How do I reset it?") |
| fits_brief | the question doesn't fit your [brief](golden-brief.md), or its evidence is under Skip |

An unanswerable record is checked for `answerable`, `clear_question` and `fits_brief` only.
It has no answer to check.

## Read a verdict

Every record gets a `"judge"` block in its `"validation"`. Here is one of the two records
from the demo with the missing step (some keys left out):

```json
"judge": {
  "status": "fix",
  "score": 0.708,
  "reasons": [
    {"check": "completeness",
     "reason": "key facts no required fact holds: Trips abroad also need the approval of the finance office.; the adjudicator: The answer leaves out the requirement for fina..."},
    ...
  ],
  "decided_by": {"faithfulness": "judges", "answerable": "code", "completeness": "adjudicator", ...},
  "models": {"judge": "gemma4:latest@eb2177adf764", "reviewer": "gemma3:4b@68ceab7e468a", ...},
  "prompts": {"judge": "judge-3", "adjudicate": "adjudicate-5", "clarity": "clarity-2"}
}
```

- **reasons:** one per failed check: what the failing judge said, then the adjudicator.
- **decided_by:** who settled each check: `code`, `judges` (both agreed), `adjudicator` or
  `unsure`.
- **models:** a local model's name carries its digest (`@eb2177adf764`), so an updated model
  judges again instead of reusing old replies.

`golden.judge.json`, next to your golden file, keeps every verdict with the labels of both
judges, the run's models, prompts and summary.

## Fix what it found

```bash
rag-titan golden review golden.json
```

The review shows `unsure` records first, then `fix` ones, each with the judge's reasons.
Confirming a `fix` record asks once more, because the judge found a problem. If you edit a
record, its verdict is dropped: a person's decision always wins.

## Use only judged records

```bash
rag-titan evaluate --golden golden.json --files docs/ --require-validated judged
```

| `--require-validated` | A question is used when |
|---|---|
| `yes` | a person validated it |
| `batch` | ... or an audit accepted its batch |
| `judged` | ... or the golden judge passed it |
| `auto` | ... or the generator accepted it (confidence 0.9 or more) |

A judge pass counts only while the record stays as it was judged. Change its question,
answer, facts or evidence, and it waits for the judge again.

`--golden` stops when a question is below the level. To leave those out instead and score the
rest, use `rag-titan evaluate --files docs/ --auto --judge`: it judges the set (only new or
changed records cost calls), scores the RAG on the judged questions and says how many it left
out. To write a set and judge it in one go: `rag-titan golden --files docs/ --size 50 --judge`.
See the [command line](cli.md#from-documents-to-a-score-in-one-command).

## Choose the models

| Role | Default | What it does |
|---|---|---|
| judge | `gemma4:latest` (Ollama) | judge A: labels every record |
| reviewer | `gemma3:4b` (Ollama) | judge B: the same, blind |
| adjudicator | the judge | decides only what A and B disagree on |

```bash
ollama pull gemma4:latest && ollama pull gemma3:4b
rag-titan golden judge golden.json --files docs/ --reviewer-model qwen3:4b
rag-titan golden judge golden.json --files docs/ --reviewer-provider anthropic
rag-titan golden judge golden.json --files docs/ --adjudicator-provider openai --adjudicator-model gpt-4o
```

Each role takes `--<role>-provider` and `--<role>-model`. Some rules:

- The judge and the reviewer must be **different models**: one judge alone is not a review.
- Local models run with temperature 0 and a fixed seed, so a rerun gives the same labels.
- A cloud model reads only its own key variable (`ANTHROPIC_API_KEY`, `OPENAI_API_KEY`,
  `GEMINI_API_KEY`, ...). A missing key stops the run before any call.
- Before the first cloud call, a note says what is sent where: each record's question,
  expected answer and the passages the judge reads.
- If a judge model also **wrote** the records, a warning says so. A model is kind to its own
  work; another model checks better.

## Reruns, cost and CI

- **Reruns are free.** Replies are cached in `.rag_titan_eval/cache.sqlite`. A record is judged
  again only when its verdict key changes. The key covers the record, the passages it reads,
  the brief, the prompt versions and the models.
- **`--only fix,unsure`** judges again only the records whose last verdict was fix or unsure
  (also `pass` and `new`).
- **`--max-calls N`** stops cleanly after N real calls per model; run the same command again to
  go on. **`--workers N`** judges N records at once.
- **`--check`**, for CI: checks with no model that every verdict is up to date, and exits
  with 1 listing the records that aren't.

```bash
rag-titan golden judge golden.json --check
# golden judge --check: all 8 verdicts are up to date.
```

Ollama keeps one model loaded at a time, so the judge works in rounds: judge A labels every
record, then judge B, then the adjudicator settles the disagreements.

## In Python

```python
from rag_titan.evaluation import judge_golden
from rag_titan.llm import OllamaLLM

result = judge_golden("golden.json", files=["docs/"], judge=OllamaLLM("gemma4:latest"),
                      reviewer=OllamaLLM("gemma3:4b"), brief="golden-brief.md")
result["summary"]["status"]          # {"pass": 5, "fix": 3, "unsure": 0}
```

A path writes the verdicts into the file and `golden.judge.json`. A list of records is
judged in memory and nothing is written.

## How accurate is it?

Benchmark **B3** tests the judge on records whose truth is known. It starts from 75 golden
records that the B1 benchmark scored right (a fifth unanswerable), which must pass. It adds
72 copies, each with one error planted by code, which must not pass. Local run, `gemma4:latest`
judge and adjudicator, `gemma3:4b` reviewer, 95% ranges:

| | Result |
|---|---|
| clean records that pass | 74 / 75 = 98.7% (92.8% to 99.8%) |
| clean records marked fix (false alarms) | 1 / 75 = 1.3% |
| clean records sent to a person | 0 / 75 |
| **planted errors caught** | **71 / 72 = 98.6% (92.5% to 99.8%)** |

| Planted error | Caught |
|---|---|
| a wrong number in the answer | 9 / 9 (all by code) |
| an invented claim in the answer | 9 / 9 |
| evidence that proves something else | 9 / 9 (all by code) |
| a step dropped from the answer | 9 / 9 |
| answerable flipped to unanswerable | 9 / 9 |
| another document gives a different answer | 8 / 9 |
| the question says "it" instead of the product | 9 / 9 |
| evidence under the brief's Skip | 9 / 9 (all by code) |

**Its weak spots, as measured:**

- **The one false alarm** flagged a record whose answer drops "without its cable" from a
  weight. We count it as a false alarm, but the judge has a point.
- **6 of the 71 catches were unsure**, not fix (4 "different answer" records and 2 "it"
  questions): a person decides them in `golden review`. The one miss is also a "different
  answer" record.
- **Clear questions are asked apart.** Before 0.16.6, the judges checked clear_question with
  the passages in view, and small models read "the answer is only in the documents" as
  unclear: 4 clean records were flagged that way (70 / 75 passed). Now clear_question is asked
  with the question alone, so those 4 pass, and all 9 questions that say "it" are caught.
- In B3, `gemma3:4b` had also written the records it reviewed; a reviewer that didn't write
  them may do better.

To run B3 yourself (from the repository, with Ollama):

```bash
python tools/benchmarks/b1_run.py --size 150 --catalogs 30     # first: a B1 golden set
python tools/benchmarks/b3_run.py --golden .rag_titan_eval/b1/golden.json
```
