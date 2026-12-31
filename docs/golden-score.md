# Score your golden set

A golden set can pass every judge check and still test almost nothing: 50 easy fact questions,
all from one document, give your RAG a high score that means little. `rag-titan golden score`
(rag-titan 0.16.7 or later) tells you, by code and with no model, whether the set is good
enough to trust a score made with it, and what to add when it is not. Two more commands then
make the set ready for a release: **critical questions** a release must pass, and a **split**
that keeps a test part aside.

![rag-titan golden score: golden.json is scored by code in five parts, one score of 57/100, readiness for each stage, critical questions from the brief's Risks, and a split into a tuning and a test part](assets/images/score-flow.svg)

## Quick start

```bash
rag-titan golden score golden.json --files docs/ --brief golden-brief.md
rag-titan golden critical golden.json --from-risks --brief golden-brief.md
rag-titan golden split golden.json
rag-titan evaluate --files docs/ --golden golden.test.json --fail-on-critical
```

![The three commands on recipe 8's judged golden set: a score of 57/100 with what to add, one critical question from the brief's Risks, and a split into 6 to tune and 3 to test](assets/images/eval-terminal/golden-score.svg)

That is a real run on the 8 questions of [recipe 8](cookbook/generate-golden.md), after the
[judge](golden-judge.md) passed 6 of them. It also ends `rag-titan golden --size N` and
`rag-titan golden judge`, in one line:

```text
Golden set score: 57/100 (C 25 · S 33 · V 75 · E 100 · R 50). Details: rag-titan golden score golden.json --files docs/
```

## The five parts

Every part is a share from 0 to 1, shown from 0 to 100, with the reason next to it:

| Part | Question it answers | How it is counted |
|---|---|---|
| **C** capabilities | Are the question types tested? | the share of the 8 types (fact, procedural, numeric, conditional, comparison, multi_hop, summary, unanswerable) with at least 2 questions |
| **S** scenarios | Does each slice of the report mean something? | the share of the slices a report shows (each `task_type`, `difficulty` and `topic` value) with at least 5 questions; how many reach 30, the size a report ranks, is said too |
| **V** trusted | Did someone check the questions? | the share the [judge](golden-judge.md) passed or a person validated (the `judged` level) |
| **E** evidence | Are the answer keys complete? | the share with evidence, an expected answer and required facts that are in it; with `--files`, every quote must still be in your documents |
| **R** risks | Is each risk of your brief tested? | the share of the [brief](golden-brief.md)'s Risks that a question covers: it holds every meaningful word of the risk ("wrong" and the like are left out; "amount" and "number" also match a fact with a digit) |

**The score** is the weighted mean of the parts, times 100. The weights are all 1; change them
with `--weights V=2,R=2` (a part of weight 0 is left out). A part that cannot be told is n/a,
left out of the mean and named: R without a brief (or without Risks in it), S when no
question has a `task_type`, `difficulty` or `topic`.

In the run above, C (25) and S (33) are low because recipe 8 asked for only 12 questions: 8
were kept, of two types, and no slice but `fact` and `easy` has 5. That is the score doing its
job: a score made with these 8 questions is a first look, not a release decision.

## Stage readiness

Each stage of a RAG needs its own labels. Each row says `ready` (5 or more questions), `thin`
or `missing`, and what to add:

| Stage | Counts the questions with |
|---|---|
| chunking | evidence quotes or spans (the chunker is scored on keeping them whole) |
| retrieval | gold evidence of any kind (also scores reranking and the context) |
| answer | an expected answer or required facts |
| citations | gold evidence or `expected_citations` |
| unanswerable | `"answerable": false` (refusing is right) |
| multi_hop | `"hops": 2` or more, or a multi_hop or comparison type |

## Warnings and advice

- **Near duplicates**: two questions whose words overlap by 80% or more count the same thing
  twice. Style rewrites (`variant_of`) and questions with other evidence ("the P4 printer" and
  "the P2 printer") are not counted.
- **Type balance**: when most questions are of one or two types.
- **To raise it**: what would raise the score most, the weakest weighted part first.

## Critical questions

Some questions must never fail: a wrong refund deadline costs more than a wrong office floor.
Mark them, and a release can be stopped on them:

```bash
rag-titan golden critical golden.json --ids g-0003 g-0017      # mark these
rag-titan golden critical golden.json --from-risks --brief golden-brief.md
rag-titan golden critical golden.json                          # list them
rag-titan golden critical golden.json --ids g-0017 --unmark    # or --unmark alone: all
rag-titan evaluate --files docs/ --golden golden.json --fail-on-critical
```

`--from-risks` marks the questions that cover one of the brief's Risks and prints which risk
marked which question, so read the list. A mark is `"critical": true` on the record; it does
not change what the judge checked, so the verdict stays.

Every evaluation prints how the critical questions did, and keeps it in the report as
`analysis["critical"]`:

```text
Critical questions: 1 of 2 passed, 1 block the release
  q3: failed (FALSE_ANSWER)
```

`--fail-on-critical` exits with code 1 then, for CI. A critical question passes only when the
evaluation knows it passed: a failed one, one whose result cannot be told (no answer label)
and one that was not asked all block. It works with `--golden`, `--auto`, `--input` and
`--runs`. With `--auto`, a critical question checked less than the level stops the run
instead of being left out.

## Keep a test part aside

Tune your settings on the questions you score with, and the score looks better than it is.
`golden split` keeps a part aside:

```bash
rag-titan golden split golden.json                    # 30% to golden.test.json
rag-titan golden split golden.json --test 0.2 --seed 1
```

It writes `golden.tune.json` (try settings on these as often as you like) and
`golden.test.json` (score on these once, at the end). The rules:

- **Each question type is split in the same share**, as near as the groups allow.
- **No leaks**: questions that share an evidence passage, the same quote, or where one is a
  rewrite or near miss of the other, stay on one side.
- **The same file and seed give the same split**; another `--seed` gives another one.
- **Critical questions are in both parts.**
- An earlier split is kept unless you add `--force`.

## From Python

```python
from rag_titan.evaluation.brief import load_brief
from rag_titan.evaluation.critical import mark_critical
from rag_titan.evaluation.generate.fingerprints import read_documents
from rag_titan.evaluation.golden import load_golden
from rag_titan.evaluation.golden_score import golden_score
from rag_titan.evaluation.golden_split import split_golden

report = golden_score("golden.json", documents=read_documents(["docs/"]),
                      brief=load_brief("golden-brief.md"), weights="V=2")
print(report["score"], report["parts"]["C"]["detail"], report["advice"])
mark_critical("golden.json", ids=["g-0007"])
split = split_golden(load_golden("golden.json"), test=0.3, seed=0)
print(len(split["tune"]), len(split["test"]), split["by_type"])
```

## What it does not tell you

- **It does not check that the answers are right.** That is the [judge](golden-judge.md)'s job,
  and V counts what it passed.
- **Risks and near duplicates are word matching.** A question that covers a risk in other
  words is not counted; read the uncovered risks before writing new questions.
- **A high score is not a big set.** S says how many slices reach 30 questions, the size at
  which a report can rank a slice; below it, every slice score has a wide error range.
