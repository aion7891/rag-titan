# Command line

Installing the package adds a `rag-titan` command. `python -m rag_titan` runs the
same tool with the same options; use it on Windows when security settings block the
`rag-titan.exe` launcher, see [Getting started](getting-started.md).

![rag-titan command line demo](assets/images/cli.svg)

## Ask one question

```bash
rag-titan ask --files handbook.pdf --question "How many leave days do I get?"
```

## Index once, ask later

```bash
rag-titan index --files handbook.pdf policy.docx --vector-store sqlite
rag-titan ask --question "How many leave days do I get?" --vector-store sqlite
rag-titan index --files new_policy.pdf --vector-store sqlite --add
```

`index` saves the chunks in a [saved vector store](vector-stores.md) (here the
file `rag_titan.db`); `ask` and `chat` without `--files` then use it. `--add`
keeps what is indexed and replaces files indexed before. `--store-path` picks
another file or folder. With `VECTOR_STORE=sqlite` in `.env`, leave out
`--vector-store`. Commands with `--files` index those files first, as before.

## Pick the retriever

```bash
rag-titan ask --files handbook.pdf --question "What does error E-4022 mean?" --retriever hybrid
```

`--retriever` (`dense`, `bm25` or `hybrid`) works with `ask`, `chat` and, with
several values, `evaluate`. See [Retrieval](retrieval.md).

## Pick the RAG type and tune it

```bash
rag-titan index --files handbook.md --vector-store sqlite --rag-type parent_child --parent-size 1200
rag-titan ask --question "What do I have to do before my last day?" --vector-store sqlite \
    --rag-type parent_child --top-k 8 --top-n 2 --parent-budget 2000 --reranker llm --trace
```

`--rag-type` is `simple` (default), `adaptive`, `parent_child`, `hyde`, `rag_fusion`, `corrective` or `iterative`. Parent-Child RAG
needs an index with parent sections, so index with `--rag-type parent_child` too.
The tuning options win over `.env` for one command; leave them out and each RAG
type uses its own defaults (see [Tuning a RAG type](configuration.md#tuning-a-rag-type)).

## Chat in a loop

```bash
rag-titan chat --files handbook.pdf policy.docx --rag-type adaptive
```

Type `exit` to quit.

## See every step

```bash
rag-titan ask --files handbook.pdf --question "How many leave days do I get?" --trace
```

Prints every step the RAG type took (search results with their files and
scores, evidence checks, rewrites) before the answer.

## Evaluate and compare

```bash
rag-titan evaluate --files docs/*.md --questions questions.json \
    --rag-type simple adaptive --chunker word paragraph --retriever dense hybrid
```

Runs every RAG type with every chunker and retriever on your test questions and
prints a report, then the questions that missed evidence or got no answer. Add
`--retrieval-only` to score search alone (fast, no LLM). See
[Evaluating RAG](evaluation.md).

## Evaluate logged data

```bash
rag-titan evaluate --input data.json --output report.json --k 5 \
    --baseline last_report.json --fail-on-regression
```

Scores the logged outputs of **any** RAG system, stage by stage: chunking,
embedding, retrieval, reranking, context, answers and end to end. It saves
`report.json` and `report.md` and prints the overall score. With `--baseline`
it lists the metrics that got worse, and `--fail-on-regression` then exits
with code 1, for scheduled runs. No model is needed. See
[Evaluating every stage](stage-evaluation.md).

## Evaluate with the analysis

```bash
rag-titan evaluate --files docs/*.md --golden golden.json
rag-titan evaluate --input data.json --golden golden.json --baseline last_report.json
```

With `--files`, rag-titan indexes your documents, asks every golden question, scores every
stage (embeddings included) and writes `rag_report.json` and `rag_report.md`. With `--input`,
it scores your logged data, and `--golden` supplies the question types and topics. Either way
the report gets the **analysis**: an error range for every number, a failure code for every
failed question, the funnel, slices and the weakest areas. See
[Find where it fails](cookbook/weakness-map.md) and the [analysis reference](analysis-reference.md).

Several `--rag-type`, `--chunker`, `--retriever` or `--reranker` values give one report each
(the setup name is added to the file name) and a comparison table. `--baseline` compares one
setup with an earlier report and lists the metrics that got worse beyond the noise of the shared
questions; `--fail-on-regression` then exits with code 1. `--golden` cannot be combined with
`--questions` or `--retrieval-only`.

### Any RAG's logs

```bash
rag-titan evaluate --runs logs.jsonl --golden golden.json --files docs/ \
    --rename query=question response=answer docs=retrieved
```

Scores a log of **any** RAG system: one JSON object per line, with the question's `id` or
`question` text and what the system produced (`answer`, `retrieved`, `context`, ...).
`--rename` maps your own field names. `--files` are the source documents: they are read to
place the returned text, not indexed. `--baseline` and `--fail-on-regression` work as above.
See [Evaluate your own RAG](cookbook/any-rag.md#5-only-have-logs).

## Compare two reports

```bash
rag-titan compare dense.json hybrid.json --names dense hybrid --output comparison.json
```

Compares two saved reports of the same golden questions, metric by metric, **question by
question**. The verdict names the better setup only when the difference is beyond noise;
task success also gets McNemar's test. See
[Compare two setups](cookbook/any-rag.md#6-compare-two-setups).

## Write golden questions

```bash
rag-titan golden --questions questions.txt --files policy.md --output golden.json
```

Writes a first draft of your golden questions: one record per question (one per
line in `questions.txt`, or a JSON list), with a suggested evidence sentence from
your files. Every record starts with `"validated": false`: you review it, write the
expected answer, then mark it validated. It never overwrites an existing file unless
you add `--force`. See [Build a golden set](cookbook/golden-set.md).

## Generate golden questions

```bash
rag-titan golden --files docs/ --size 50 --verifier-model qwen3:4b
rag-titan golden --files docs/ --questions questions.txt --verify --verifier-model qwen3:4b
rag-titan golden --files docs/ --size 50 --verifier-provider anthropic   # local writer, Claude checks
rag-titan golden --files docs/ --size 50 --mix "fact=3,multi_hop=2" --styles none
```

With `--size`, a model writes questions from your documents and a second model checks each one;
only questions that pass are written to `golden.json`, beside `golden.candidates.jsonl` (every
candidate and why it was dropped) and `golden.quality.json`. With `--verify`, your own questions
keep their wording and get their evidence found and checked; one that fails a check is kept for
review with a note. The writing model is the one of your settings (`LLM_PROVIDER`,
`LLM_MODEL`); `--verifier-model` picks the checking model and `--verifier-provider` its provider,
which then uses only its own key variable (`ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, ...). `--mix` sets the
shares of the question types (comparison, multi-hop and summary need several passages) and
`--styles` the shares of the wordings (`natural`, `paraphrase`, `keyword`, `noisy`; `none` for
natural questions only); both go with `--size`, and the shares need not add up to 1. Replies are
cached, so a rerun is free, and an existing file is never overwritten. See
[Generate a golden set](cookbook/generate-golden.md) and the
[reference](golden-generation.md).

## Review or audit golden questions

```bash
rag-titan golden review golden.json              # check each question: c, w, e, s, q
rag-titan golden audit golden.json --size 100    # check a random sample of 100
```

`review` shows one question at a time with its evidence: correct validates it, wrong moves
it to `golden.rejected.jsonl` with your reason, edit changes its answer and required facts.
`audit` draws a sample within each question type; when the 95% upper bound of the error rate
is 10% or less, every question the generator accepted is marked as an audited batch, which
`--require-validated batch` uses. Both save after every answer and keep
`golden.original.json`. See [Generate a golden set](cookbook/generate-golden.md#3-review-a-sample).
When the set was judged, `review` shows unsure and fix records first, with the judge's reasons.

## Judge golden questions

```bash
rag-titan golden judge golden.json --files docs/                    # gemma4 + gemma3, local
rag-titan golden judge golden.json --files docs/ --reviewer-provider anthropic
rag-titan golden judge golden.json --files docs/ --only fix,unsure  # judge again
rag-titan golden judge golden.json --check                          # CI: no model
```

Checks each golden record, never your RAG's answers. Code checks first, then two blind
judges, then an adjudicator for what they disagree on. Each record gets a status in its
`"validation"` (`pass`, `fix` or `unsure`), with the reasons, and `golden.judge.json` keeps
every verdict. The judge is `gemma4:latest` and the reviewer `gemma3:4b` on Ollama, unless
`--judge-*`, `--reviewer-*` or `--adjudicator-*` pick others. `--require-validated judged`
then scores with the records it passed. See [Judge your golden set](golden-judge.md).

To write a set and judge it in one go: `rag-titan golden --files docs/ --size 50 --judge` (the
role options pick the judges; if the judges stop, go on with `rag-titan golden judge FILE`).

## From documents to a score in one command

```bash
rag-titan evaluate --files docs/ --auto                  # golden.json: used again, or written
rag-titan evaluate --files docs/ --auto --judge          # judged too: scores judged questions
rag-titan evaluate --files docs/ --auto --regenerate     # the documents changed: a new set
```

![rag-titan evaluate --auto: golden.json is used again or written, the documents are compared with its fingerprints, two models judge it, it says what it trusts and scores the RAG](assets/images/auto-flow.svg)

1. **The golden set** (`--golden`, default `golden.json`) is used again when it is there, with
   no model call; when it is not, the models of your settings write it (`--size`, default 50,
   `--brief`, `--verifier-model`). It is never overwritten: `--regenerate` writes
   `golden-v2.json` (or `-v3`, ...) and uses that one.
2. **With `--judge`**, the default judges (`gemma4:latest` and `gemma3:4b`) check it. Only new
   or changed records cost calls. For other judges, run `rag-titan golden judge` first.
3. **Did the documents change?** A new set keeps a fingerprint of each document in
   `golden.quality.json`. A document that changed, was added or was removed since is named, so
   you know which questions may be out of date. A set written by hand or before 0.16.6 gets a
   note that it can't tell.
4. **What it trusts.** It scores only the questions checked enough, `judged` with `--judge`
   (passed by the judges, or checked by a person) and `auto` without (also accepted by the
   generator); `--require-validated` picks another level. One line says what it used:
   `8 questions: 0 checked by a person, 6 passed the judge, 2 to fix, 0 unsure, 8 accepted by
   the generator; scored on 6 (level judged).` (`--golden` alone stops instead, when a question
   is below the level.)
5. **The score**: the same report as `rag-titan evaluate --golden`, every stage with ranges.

## Score a golden set

```bash
rag-titan golden score golden.json                                   # code only, no model
rag-titan golden score golden.json --files docs/ --brief golden-brief.md --weights V=2
rag-titan golden score golden.json --json                            # for scripts and CI
```

Is the set good enough to trust a score made with it? Five parts, each from 0 to 100: C the
question types tested, S the report's slices with 5 or more questions, V the share the judge
passed or a person checked, E complete answer keys (with `--files`, quotes still in the
documents), R the brief's Risks a question covers. Then one score (their weighted mean), a
`ready`, `thin` or `missing` row for each stage, warnings (near duplicates, type balance) and
what to add. `rag-titan golden --size N` and `golden judge` end with the score in one line.
See [Score your golden set](golden-score.md).

## Critical questions and a test part

```bash
rag-titan golden critical golden.json --ids g-0003 g-0017      # a release must pass these
rag-titan golden critical golden.json --from-risks --brief golden-brief.md
rag-titan golden split golden.json --test 0.3                  # golden.tune.json + .test.json
rag-titan evaluate --files docs/ --golden golden.test.json --fail-on-critical
```

`critical` marks questions with `"critical": true` (`--unmark` takes the mark away; alone it
lists them). Every evaluation then prints how they did, and `--fail-on-critical` exits with 1
when one failed, has no known result or was not asked. `split` keeps a test part aside:
each question type in the same share, questions that share evidence on one side, critical
questions in both, the same split for the same `--seed`. See
[Score your golden set](golden-score.md#critical-questions).

## Richer answer keys

```bash
rag-titan golden suggest golden.json                       # a model suggests answer keys
rag-titan golden review golden.json --by "Asha"            # accept all, some or none
rag-titan golden sizes golden.json --files docs/           # short, long, crossing evidence
rag-titan golden distractors golden.json --files docs/     # look-alikes that do not answer
rag-titan golden from-report golden.json --report rag_report.json --files docs/
rag-titan evaluate --golden golden.json --files docs/ --blocks
```

`suggest` uses the judge's model (`--judge-*`) and keeps what passes the code checks as
`"suggested"`: other wordings of each required fact and claims only a wrong answer makes.
`review` turns the ones you accept into `fact_variants` and `forbidden_claims`, and `--by` (or
`RAG_TITAN_REVIEWER`) keeps your name with each decision of `review` and `audit`. `sizes`
labels each evidence short, long or crossing. `distractors` (judge's model) adds look-alikes
that do not answer, scored as `gold_above_distractors`. `from-report` writes a rewrite and a
near miss of each failed question of a report (the writing model; `--verifier-model` checks)
to `golden.from-report.json`. `--ids` and `--force` pick and ask again with `suggest` and
`distractors`. `evaluate --blocks` scores whether tables, lists and code stayed whole. See
[Richer answer keys](golden-answer-keys.md).

## Write a brief

```bash
rag-titan golden brief --files docs/                          # writes golden-brief.md
rag-titan golden --files docs/ --size 50 --brief golden-brief.md
rag-titan golden judge golden.json --files docs/ --brief golden-brief.md
```

A brief says what the golden set should test: who asks, the topics to focus on or skip, what
people ask that the documents don't answer. Only what you change from the default is used.
See [Write a brief](golden-brief.md).

## Check an OKF bundle

```bash
rag-titan okf validate examples/okf_bundle            # errors and warnings; exit 1 on errors
rag-titan okf validate bundle.zip --strict --json     # warnings fail too; JSON for CI
rag-titan okf info examples/okf_bundle                # concepts by type, trust tier, status
```

Needs `pip install "rag-titan[okf]"`. A `.zip` given to `--files` is indexed as a bundle,
and so is a folder with OKF content (an `okf_version` in its root `index.md`, or concept files
whose frontmatter has a `type`); any other folder is read file by file. See
[OKF knowledge bundles](okf.md).

## Options

| Option        | Used by     | Meaning                                   |
|---------------|-------------|-------------------------------------------|
| `--files`     | ask, chat, evaluate | PDF, DOCX, MD or TXT files (required, except with `--input`) |
| `--rag-type`  | ask, chat, index, evaluate | `simple` (default), `adaptive`, `parent_child`, `hyde`, `rag_fusion`, `corrective` or `iterative`; evaluate takes several |
| `--retriever` | ask, chat, evaluate | `dense`, `bm25` or `hybrid`; evaluate takes several |
| `--reranker`  | ask, chat, evaluate | `keyword`, `none`, `mmr`, `llm` or `cross_encoder`; evaluate takes several |
| `--top-k`, `--top-n` | ask, chat, evaluate | chunks searched and kept (default: each RAG type's own; `--top-k` 5 with `--retrieval-only`) |
| `--max-attempts` | ask, chat, evaluate | adaptive: searches before giving up (default 2) |
| `--parent-size` | ask, chat, index, evaluate | parent_child: largest parent section in characters, when indexing (default 1500) |
| `--texttiling-window` | ask, chat, index, evaluate | texttiling chunker: sentences compared on each side of a possible cut, when indexing (default 3) |
| `--okf-include` | ask, chat, index, evaluate | OKF bundles: `current` (default) or `all` concepts, when indexing |
| `--okf-min-trust` | ask, chat, index, evaluate | OKF bundles: lowest trust tier to index (default `unverified`) |
| `--parent-budget` | ask, chat, evaluate | parent_child: most characters of sections given to the model (default 3000) |
| `--hyde-with-question`, `--no-hyde-with-question` | ask, chat, evaluate | hyde: also search with the question (default on) |
| `--fusion-queries` | ask, chat, evaluate | rag_fusion: rewordings of the question to search with (default 3) |
| `--crag-upper`, `--crag-lower` | ask, chat, evaluate | corrective: grades (0-10) that make the evidence correct / incorrect (default 7 and 3) |
| `--crag-refine`, `--no-crag-refine` | ask, chat, evaluate | corrective: give the model only the useful sentences (default on) |
| `--crag-max-retries` | ask, chat, evaluate | corrective: times to search again, `0` grades only (default 1) |
| `--iterative-max-steps` | ask, chat, evaluate | iterative: think-then-search rounds after the first search, `0` searches once (default 3) |
| `--hybrid-dense-weight`, `--hybrid-bm25-weight` | ask, chat, evaluate | hybrid: how much each search's ranking counts when fused, above 0 (default 1.0) |
| `--question-weight` | ask, chat, evaluate | hyde, rag_fusion: how much the question's own search counts against the made-up queries' (default 1.0) |
| `--rrf-keep-top`, `--no-rrf-keep-top` | ask, chat, evaluate | keep every search's #1 chunk when lists are fused (default off) |
| `--vector-store`, `--store-path` | ask, chat, index | a [saved index](vector-stores.md) |
| `--add`       | index       | add to the saved index instead of starting over |
| `--log-level` | ask, chat, evaluate | `DEBUG`, `INFO` or `WARNING` (default) |
| `--question`  | ask         | the question to answer (required)         |
| `--trace`     | ask         | also print every step taken               |
| `--questions` | evaluate    | questions JSON file (required with `--files`) |
| `--chunker`   | evaluate    | one or more chunkers to compare, e.g. `paragraph markdown texttiling` |
| `--chunk-size`, `--chunk-overlap` | evaluate | used by every setup  |
| `--retrieval-only` | evaluate | score search only, no LLM             |
| `--input`     | evaluate    | JSON data file to score, instead of `--files` and `--questions` |
| `--output`    | evaluate    | JSON report path with `--input` (default `rag_report.json`); a `.md` is saved next to it |
| `--k`         | evaluate    | results scored per query with `--input` (default 5) |
| `--baseline`  | evaluate    | an earlier JSON report: list what got worse |
| `--fail-on-regression` | evaluate | exit with code 1 when a metric got worse than the baseline |
| `--fail-on-critical` | evaluate | with `--golden`, `--auto`, `--input` or `--runs`: exit with code 1 when a critical golden question did not pass |
| `--require-validated` | evaluate | with `--golden`: use only questions a person validated (`yes`), also audited batches (`batch`), also ones the golden judge passed (`judged`), or also ones the generator accepted (`auto`); with `--auto` it keeps those and leaves the others out |
| `--auto` | evaluate | with `--files`: use `golden.json` (or `--golden`) or write one, then score the RAG on it |
| `--size`, `--brief`, `--verifier-model` | evaluate | with `--auto`: for a new golden set (default size 50) |
| `--judge` | evaluate, golden | with `--auto`, or with `golden --size`: two blind judges check the set |
| `--regenerate` | evaluate | with `--auto`: write a new golden set even when one is there |
| `--questions` | golden      | questions, one per line (.txt) or a JSON list |
| `--files`     | golden      | your documents, to suggest or find evidence quotes |
| `--output`    | golden      | where to write (default `golden.json`) |
| `--force`     | golden      | template mode: overwrite `--output` if it exists |
| `review FILE`, `audit FILE` | golden | a person checks each question, or a sample of `--size` (default 100, `--seed` 0) |
| `judge FILE` | golden | two blind models check each record ([Judge your golden set](golden-judge.md)) |
| `--judge-provider`, `--judge-model`, `--reviewer-*`, `--adjudicator-*` | golden judge | the model of each role (default: `gemma4:latest` judges, `gemma3:4b` reviews, the judge adjudicates) |
| `--only` | golden judge | judge again only these last verdicts, e.g. `fix,unsure` (also `pass`, `new`) |
| `--check` | golden judge | check with no model that every verdict is up to date; exit 1 if not |
| `score FILE` | golden | score the set by code: five parts, readiness per stage, what to add ([Score your golden set](golden-score.md)) |
| `--weights`, `--json` | golden score | the weights of the parts, e.g. `V=2,R=2` (default all 1); print JSON |
| `critical FILE` | golden | list, mark (`--ids`, `--from-risks` with `--brief`) or `--unmark` the critical questions |
| `split FILE` | golden | write `FILE.tune.json` and `FILE.test.json`; `--test` the share kept aside (default 0.3), `--seed`, `--force` |
| `brief [FILE]` | golden | write the default brief (`golden-brief.md`); `--show` prints it, `--force` replaces a file |
| `--brief` | golden | with `--size`, `golden judge`, `golden score` or `golden critical --from-risks`: a brief file saying what to test |
| `--size`      | golden      | generate this many questions from `--files` with a model |
| `--verify`    | golden      | with `--questions`: find and check the evidence with the models |
| `--mix`       | golden      | with `--size`: shares of the question types, e.g. `fact=3,multi_hop=2` (default: the [default mix](golden-generation.md#the-plan)) |
| `--styles`    | golden      | with `--size`: shares of the wordings, e.g. `natural=7,keyword=3`, or `none` (default: natural 70, paraphrase 15, keyword 10, noisy 5) |
| `--verifier-model` | golden | the checking model (default: the writing model) |
| `--verifier-provider` | golden | the checking model's provider, with its own key only (default: the writing model's) |
| `--workers`, `--max-calls`, `--seed` | golden | model calls at once (default 1), the most real calls to each model, the seed (default 0) |
| `--workspace` | golden      | the folder of the reply cache (default `.rag_titan_eval`) |
| `--include-review`, `--keep-parametric` | golden | also write questions waiting for review; keep questions answered without documents |
| `--version`   | –           | print the version                         |

The CLI also reads your `.env` file, see [Configuration](configuration.md).
