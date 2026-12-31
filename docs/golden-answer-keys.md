# Richer answer keys

A golden question's answer key says what a right answer is. Until now it held the expected
answer and its required facts, so "within one day" missed the fact "24 hours", and an answer
that also said "48 hours" could still pass. rag-titan 0.16.8 makes the key exact, and adds
tests a golden set could not express before:

| What | Command | Model? |
|---|---|---|
| Other wordings of a fact, and claims only a wrong answer makes | `golden suggest`, then `golden review` | suggests; a person accepts |
| Who approved, and when | `golden review --by` / `audit --by` | no |
| How big each evidence is: short, long, crossing a heading | `golden sizes` | no |
| Were tables, lists and code kept whole by the chunker? | `evaluate --blocks` | no |
| Look-alike passages that do not answer, and a reranking score | `golden distractors` | yes |
| New tests where a report says the pipeline broke | `golden from-report` | yes |

![Recipe 8's judged golden set: gemma4 suggests answer keys for 7 of 7 questions, a person accepts them, code scores them; 7 short evidences; look-alikes for 4 questions with gold above distractors 1.00; 3 failed questions of a real report give 1 near miss](assets/images/keys-flow.svg)

## Quick start

```bash
rag-titan golden suggest golden.json                       # a model suggests answer keys
rag-titan golden review golden.json --by "Asha"            # you accept all, some or none
rag-titan golden sizes golden.json --files docs/           # short, long, crossing evidence
rag-titan golden distractors golden.json --files docs/     # look-alikes that do not answer
rag-titan golden from-report golden.json --report rag_report.json --files docs/
```

![The four commands on recipe 8's judged set: answer keys suggested for 7 of 7 questions, 7 short evidences, distractors for 4 of 7 questions, and from a real report's 3 failed questions one near miss, with the drafts that were dropped and why](assets/images/eval-terminal/golden-keys.svg)

That is a real run on the 8 questions of [recipe 8](cookbook/generate-golden.md), after the
[judge](golden-judge.md). The report is a real `rag-titan evaluate` of the same set (gemma3:4b
answers, nomic-embed-text embeds): 5 of 8 questions passed.

## Fact variants and forbidden claims

```json
{"id": "g-0001", "question": "How many hours do you have to report a lost laptop?",
 "expected_answer": "You have 24 hours to report a lost laptop to the IT help desk.",
 "required_facts": ["24 hours"],
 "fact_variants": {"24 hours": ["one day", "twenty-four hours"]},
 "forbidden_claims": ["48 hours", "no time limit"]}
```

| The RAG's answer | Before | With the keys |
|---|---|---|
| "Within one day." | the fact is missing | a variant counts: `required_fact_coverage` 1.0 |
| "Within 48 hours, or one day for laptops." | passes | **FORBIDDEN_CLAIM**: the answer fails, and a [critical question](golden-score.md#critical-questions) blocks the release |

- **Both keys are optional.** A file without them loads and scores as before, and a report
  only gets the new numbers (`forbidden_claim_rate`, the FORBIDDEN_CLAIM failure code) when a
  question has forbidden claims.
- **Code scores them, no model**: a variant is matched like its fact; a claim is found when
  the answer has it as whole words (case does not matter).
- **`check_golden` and the load check them**: a variant must belong to a listed required fact,
  and a forbidden claim must not be in the expected answer, the evidence or a fact.

### A model suggests, a person accepts

```bash
rag-titan golden suggest golden.json                          # gemma4:latest on Ollama
rag-titan golden suggest golden.json --judge-model qwen3:4b --ids g-0001 --force
```

The judge's model (`--judge-provider`, `--judge-model`) reads each question, its answer, facts
and evidence. Code then checks every suggestion: a variant must keep the fact's numbers, a claim
must be specific (two words or a number) and must not be in the answer or the evidence. What
passes is kept as `"suggested"`, which no score reads. `golden review` shows it:

```text
  Suggested answer keys (a model wrote them; accept only what is right):
    'team lead' may also be written 'supervisor'
    'team lead' may also be written 'manager'
    a right answer never says 'no approval'
    a right answer never says 'HR approval'
  Suggested keys: (a) accept all  (p) pick  (n) none  (s) later  (q) quit:
```

Pick, don't accept all: in the run above, gemma4 also suggested "manager" for "team lead", and
"two weeks" for "at least two weeks", which drops the "at least". A question already reviewed is
asked about its suggestions only. An edit to the answer drops a key that no longer fits.

### Who approved, and when

```bash
rag-titan golden review golden.json --by "Asha"
export RAG_TITAN_REVIEWER="Asha"            # or once, for every review and audit
```

Every decision of `golden review` and `golden audit` now keeps the date (`"at"`), and the
name when you give one (`"by"`). The name is never read from git or your computer.

## Evidence sizes

```bash
rag-titan golden sizes golden.json --files docs/
```

| Size | The evidence is | What it tests |
|---|---|---|
| `short` | one sentence of at most 25 words | any chunker keeps it whole |
| `long` | several sentences, a list or more words | chunk size |
| `crossing` | over a blank line or a heading | chunk boundaries and overlap |

The generator labels new questions itself. `evidence_size` is then a slice of every report, the
"chunks split the evidence" advice names long and crossing questions, and `golden score`'s
chunking row counts them. Recipe 8's 7 answerable questions are all short: the score says to
add questions whose evidence is a list, a table or two paragraphs.

## Tables, lists and code kept whole?

```bash
rag-titan evaluate --golden golden.json --files docs/*.md --blocks
```

```text
Structural blocks: 5 found in --files (2 table rows, 1 list, 1 code block, 1 quote): 80% kept whole by the chunker.
```

Code finds each table row, each whole list, each fenced code block and each quote in your
Markdown (with the Markdown chunker's own parser), and the chunking stage scores
`structural_integrity`: the share no chunk boundary cuts. It is opt-in, so other reports stay
the same. On the 13 blocks of `examples/chunker_gold.json`, labelled by hand, it finds all 13.

## Distractors on purpose

```bash
rag-titan golden distractors golden.json --files docs/
```

```text
question:    When must you submit a leave request?
gold:        Request leave in the HR portal at least two weeks before the first day off.
distractor:  Sick days do not count as leave. ...        (on the topic, does not answer)
```

Keyword search finds the passages closest to each question (about one paragraph each) that do
not hold its evidence; the judge's model keeps only those that do **not** answer it, at most 3,
as `related_evidence`. A passage that answers too is only counted: the question may need
`alternative_evidence`.

`rag-titan evaluate` then scores **gold above distractors** for retrieval and reranking: the
share of questions whose right chunk ranks above every look-alike (the whole list counts, and
an alternative counts as right). It is the clearest test of a reranker, and it appears only
when a question has distractors. On recipe 8, gemma4 found look-alikes for 4 of 7 questions,
and the built-in RAG ranked the gold above them every time (1.00).

## New tests where it broke

```bash
rag-titan evaluate --golden golden.json --files docs/*.md --output rag_report.json
rag-titan golden from-report golden.json --report rag_report.json --files docs/
rag-titan golden review golden.from-report.json
```

For each failed answerable question of the report, two drafts:

- **a rewrite**: the same question in other words, checked by the round trip. Is the pipeline
  fragile? A question already far from its evidence's words gets the keyword rewrite instead.
- **a near miss**: one detail changed, so the documents no longer answer it. Does the pipeline
  admit it does not know?

Both carry `"from_failure": {"id": "g-0004", "code": "OVER_REFUSAL"}`, are never validated, and
go to `golden.from-report.json` (never over a file: `-v2`, `-v3`, ...), with the dropped ones
and why in `golden.from-report.candidates.jsonl`. Review them, then copy the ones to keep into
your golden file. The writing model is the one of your settings; `--verifier-model` checks.

On recipe 8's report (g-0004 OVER_REFUSAL, g-0005 FALSE_ANSWER, g-0008 RETRIEVAL_MISS), it wrote
one near miss, "What steps must be taken prior to scheduling a personal journey?", and dropped
three drafts with the reason: g-0004's rewrite was worded like g-0008, which is already in the
set; g-0005 is unanswerable, so it has no evidence to write from.

## From Python

```python
from rag_titan.evaluation.generate.distractors import find_distractors
from rag_titan.evaluation.generate.fingerprints import read_documents
from rag_titan.evaluation.generate.from_report import golden_from_report
from rag_titan.evaluation.generate.suggest import suggest_keys
from rag_titan.evaluation.golden_sizes import label_sizes
from rag_titan.evaluation.stages.blocks import detect_blocks
from rag_titan.llm import OllamaLLM

documents = read_documents(["docs/"])
judge = OllamaLLM("gemma4:latest")
print(suggest_keys("golden.json", judge))               # then: rag-titan golden review
print(label_sizes("golden.json", documents))            # {"short": 7, "long": 0, ...}
print(find_distractors("golden.json", documents, judge))
print(len(detect_blocks(documents)))                    # table rows, lists, code, quotes
result = golden_from_report("rag_report.json", "golden.json", files=["docs/"],
                            llm=OllamaLLM("gemma3:4b"), verifier=OllamaLLM("qwen3:4b"))
print(result["path"], result["dropped"])
```

## What it does not do

- **It never accepts a suggestion for you.** Suggested keys wait in `"suggested"` until a person
  decides, and from-report drafts are never added to the golden file.
- **Forbidden claims are word matching.** "forty-eight hours" does not match "48 hours"; add the
  wording you expect as another claim.
- **Small local models are cautious about look-alikes.** gemma4 left out passages a person
  would call look-alikes; a stronger judge model finds more.
