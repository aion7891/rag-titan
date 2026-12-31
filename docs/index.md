---
title: Home
hide:
  - toc
---

![rag-titan: a Swiss Army knife for RAG](assets/images/banner.svg)

[![PyPI version](https://img.shields.io/pypi/v/rag-titan?label=pypi)](https://pypi.org/project/rag-titan/)
[![PyPI Downloads](https://static.pepy.tech/personalized-badge/rag-titan?period=total&units=INTERNATIONAL_SYSTEM&left_color=BLACK&right_color=GREEN&left_text=downloads)](https://pepy.tech/projects/rag-titan)

[Already have a RAG? Evaluate it →](cookbook/index.md#choose-your-path){ .md-button .md-button--primary }
[New here? Get started →](getting-started.md){ .md-button }
[No test questions? Generate them →](#golden-data){ .md-button }

RAG lets a language model answer questions about *your* documents. It first
**finds** the most relevant pieces of text, then asks the model to **answer
using only those pieces**.

With `rag-titan` you get:

- **Many RAG types, one API.** Switch with one word (`rag_type="adaptive"`), and
  see every step a type took with `run()`. → [RAG types](rag-types.md)
- **Answers grounded in your files.** The model answers only from your documents
  and cites the chunks and pages it used, running locally with Ollama.
- **Index once, ask later.** Keep the index in one SQLite file (nothing to
  install), Chroma or Qdrant, and add or replace files as they change.
  → [Vector stores](vector-stores.md)
- **Search by meaning, exact words, or both.** Hybrid search fuses vector and
  BM25 keyword search, so error codes are found as well as reworded questions.
  → [Retrieval](retrieval.md)
- **Chunking your way.** Ten chunkers, from fixed word windows to whole
  sentences, paragraphs, heading sections, pages or Markdown tables, lists and
  code, and TextTiling for text without headings. → [Chunking methods](chunking.md)
- **Measure, don't guess.** Compare any chunker with any RAG type on your own
  questions in one command. → [Evaluating RAG](evaluation.md)
- **Find the stage that fails.** Score chunking, embedding, retrieval, reranking,
  context and answers of **any** RAG system from its logged outputs, with a 0 to 100
  scorecard and regression checks. → [Evaluating every stage](stage-evaluation.md)
- **Generate your golden data.** No test questions yet? rag-titan writes them from
  your documents (question, answer and the quote that proves it), a second model
  checks each one, and two more models judge the set. → [Golden data](#golden-data)
- **Already have a RAG?** Evaluate it in 6 simple steps, no model needed.
  → [Evaluation cookbook](cookbook/index.md#choose-your-path)
- **Watch it work in your browser.** The [RAG playground](rag-playground.md) lights
  up every step on a live flow diagram; the [chunk playground](playground.md)
  shows how text is cut.
- **Easy to change.** Swap the LLM, embedder, vector store, chunker or RAG type by
  inheriting one base class. → [Extending rag-titan](extending.md)

```python
from rag_titan import RAGTitan

rag = RAGTitan(rag_type="simple")
rag.index(["handbook.pdf"])
print(rag.ask("How many leave days do I get?"))
```

![rag-titan overview](assets/images/overview.svg)

## Golden data

To evaluate a RAG you need **golden data**: questions with the right answer and the
passage that proves it. rag-titan writes them from your documents, checks each one
with a second model, and lets two more models judge the set before you trust it:

![How rag-titan makes golden data: a model writes 32 candidate questions from 3 documents, another model and code checks drop 23, golden.json keeps 8, two blind judges mark 6 pass and 2 fix, a person reviews, then rag-titan evaluate uses only judged records](assets/images/golden-flow.svg)

```bash
rag-titan golden --files docs/ --size 12 --verifier-model qwen3:4b    # 1. write and check
rag-titan golden judge golden.json --files docs/                      # 2. two blind judges
rag-titan golden review golden.json                                   # 3. you fix what they found
```

Every number in the picture comes from a real run with local models. The judges
caught a record whose answer left out that trips abroad also need the finance
office's approval: the model that checked it while writing had let it through.

Or all of it in one command, up to your RAG's score:

```bash
rag-titan evaluate --files docs/ --auto --judge
```

![rag-titan evaluate --auto: golden.json is used again or written, the documents are compared with its fingerprints, two models judge it, it says what it trusts and scores the RAG](assets/images/auto-flow.svg)

[Generate a golden set →](cookbook/generate-golden.md){ .md-button .md-button--primary }
[Judge it →](golden-judge.md){ .md-button }
[Write a brief →](golden-brief.md){ .md-button }

Is the set good enough to trust a score? `rag-titan golden score golden.json` says it by code,
with what to add; `golden critical` marks the questions a release must pass, and
`golden split` keeps a test part aside. → [Score your golden set](golden-score.md)

Make each answer key exact: a model suggests other wordings of a fact and claims only a wrong
answer makes, you accept them in `golden review`, and code scores them. `golden sizes`,
`golden distractors` and `golden from-report` add tests a set could not express before.
→ [Richer answer keys](golden-answer-keys.md)

## Where to go next

| I want to...                         | Read                                   |
|--------------------------------------|----------------------------------------|
| install it and ask my first question | [Getting started](getting-started.md)  |
| learn evaluation with copy-and-run recipes | [Evaluation cookbook](cookbook/index.md) |
| go from my documents to a score in one command | [evaluate --auto](cli.md#from-documents-to-a-score-in-one-command) |
| generate golden questions from my documents | [Generate a golden set](cookbook/generate-golden.md) |
| check my golden set before I trust it | [Judge your golden set](golden-judge.md) |
| say who asks and what to test | [Write a brief](golden-brief.md) |
| know if my golden set is good enough, and gate a release | [Score your golden set](golden-score.md) |
| make answer keys exact, and add tests where my RAG broke | [Richer answer keys](golden-answer-keys.md) |
| run RAG types in my browser          | [RAG playground](rag-playground.md)    |
| choose a RAG type                    | [RAG types](rag-types.md)              |
| compare setups on my own questions   | [Evaluating RAG](evaluation.md)        |
| score every stage of a RAG pipeline  | [Evaluating every stage](stage-evaluation.md) |
| look up a metric and its formula     | [Evaluation metrics](evaluation-metrics.md) |
| understand each part                 | [Building blocks](building-blocks.md)  |
| change models or chunk sizes         | [Configuration](configuration.md)      |
| add my own vector store or LLM       | [Extending rag-titan](extending.md)    |
