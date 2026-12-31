<p align="center">
  <a href="https://aion7891.github.io/rag-titan/"><img src="https://cdn.jsdelivr.net/gh/aion7891/rag-titan@main/docs/assets/images/banner.svg" alt="rag-titan: a Swiss Army knife for RAG. Many RAG types, one simple API, runs locally." width="100%"></a>
</p>

<p align="center">
  <a href="https://pypi.org/project/rag-titan/"><img src="https://img.shields.io/pypi/v/rag-titan?label=pypi" alt="PyPI version"></a>
  <a href="https://pepy.tech/projects/rag-titan"><img src="https://static.pepy.tech/personalized-badge/rag-titan?period=total&units=INTERNATIONAL_SYSTEM&left_color=BLACK&right_color=GREEN&left_text=downloads" alt="PyPI Downloads"></a>
  <a href="https://pypi.org/project/rag-titan/"><img src="https://img.shields.io/pypi/pyversions/rag-titan" alt="Python versions"></a>
  <a href="https://github.com/aion7891/rag-titan/actions/workflows/tests.yml"><img src="https://github.com/aion7891/rag-titan/actions/workflows/tests.yml/badge.svg" alt="Tests"></a>
  <a href="https://aion7891.github.io/rag-titan/"><img src="https://img.shields.io/badge/docs-GitHub%20Pages-blue.svg" alt="Documentation"></a>
  <a href="https://github.com/aion7891/rag-titan/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-MIT-green.svg" alt="License: MIT"></a>
</p>

<p align="center">
  <a href="https://aion7891.github.io/rag-titan/"><b>📖 Documentation</b></a> ·
  <a href="https://aion7891.github.io/rag-titan/getting-started/">Getting started</a> ·
  <a href="https://aion7891.github.io/rag-titan/rag-types/">Supported RAG types</a> ·
  <a href="https://aion7891.github.io/rag-titan/api/core/">API reference</a> ·
  <a href="https://pypi.org/project/rag-titan/">PyPI</a>
</p>

<p align="center">
  <a href="https://aion7891.github.io/rag-titan/"><img src="https://cdn.jsdelivr.net/gh/aion7891/rag-titan@main/docs/assets/images/overview.svg" alt="rag-titan overview: index your files once, then ask questions" width="100%"></a>
</p>

## Why rag-titan?

- **Many RAG types, one API.** Seven today (`simple`, `adaptive`, `parent_child`, `hyde`, `rag_fusion`, `corrective`, `iterative`). Switch with one word: `rag_type="adaptive"`.
- **Runs 100% locally** with [Ollama](https://ollama.com), so your documents never leave your machine. Or let **Claude**, **OpenAI**, **Gemini**, **OpenRouter** or **Hugging Face** write the answers (`LLM_PROVIDER=claude`, `openai`, `gemini`, ... and your key), or a local LM Studio or vLLM server: nothing extra to install. [Setup →](https://aion7891.github.io/rag-titan/configuration/#openai-gemini-openrouter-hugging-face-and-local-servers)
- **Grounded answers.** The model answers only from your files and cites the chunks it used.
- **Search by meaning, by exact words, or both.** `RETRIEVER=hybrid` fuses vector and BM25 keyword search (RRF), so error codes and ids are found as well as questions in other words. On the [help desk example](https://aion7891.github.io/rag-titan/retrieval/) the right file came first for 6 of 6 questions with hybrid, 5 with vectors alone and 3 with keywords alone. `HYBRID_DENSE_WEIGHT`, `HYBRID_BM25_WEIGHT` and `RRF_KEEP_TOP` tune the fusion.
- **Index once, ask later.** Save the index in one SQLite file (nothing to install), Chroma or Qdrant: `rag-titan index --files handbook.pdf --vector-store sqlite`, then ask as often as you like. Adding a file replaces its old chunks, and a mixed-up embedding model is caught. [Vector stores →](https://aion7891.github.io/rag-titan/vector-stores/)
- **Chunking your way.** Ten chunkers: by words, characters or model tokens (tiktoken or your own tokenizer), recursive separators, structure-aware chunkers that keep sentences, paragraphs, heading sections, pages or whole Markdown tables, lists and code together, and TextTiling, which cuts text without headings where the topic changes. [Try them live in the chunk playground →](https://aion7891.github.io/rag-titan/playground/)
- **Open Knowledge Format (OKF) bundles.** Check a bundle with `rag-titan okf validate`, and index it so answers come from current knowledge and show each passage's trust tier (human-reviewed, machine-confirmed, unverified). [OKF bundles →](https://aion7891.github.io/rag-titan/okf/)
- **Watch every step, in your browser.** The [RAG playground →](https://aion7891.github.io/rag-titan/rag-playground/) runs the real package (Pyodide) side by side for any chunker and RAG type, and lights up each step on a live flow diagram: click a step to see the chunks it found. Recorded answers work instantly; a live mode with your own Ollama is work in progress.
- **PDF, Word, Markdown and text files**, with paragraphs, headings and pages kept for the chunkers.
- **Measure, don't guess.** Compare any chunker with any RAG type on your own questions in one command (`rag-titan evaluate`): recall, MRR, nDCG, answered rate and p95 time, plus every step of a run with `--trace`. [Evaluating RAG →](https://aion7891.github.io/rag-titan/evaluation/)
- **Generate your golden data.** No test questions yet? `rag-titan golden` writes them from your documents (question, answer and the quote that proves it), a second model checks each one, and `rag-titan golden judge` has two more models judge the set blind. `rag-titan evaluate --files docs/ --auto --judge` does it all and scores your RAG, in one command. A short brief says who asks and what to skip. [Golden data →](https://aion7891.github.io/rag-titan/cookbook/generate-golden/)
- **Find the stage that fails, in any RAG system.** Pass the logged outputs of your pipeline (rag-titan or not) and get 70+ metrics for chunking, embedding, retrieval, reranking, context, answers and end to end, a 0 to 100 scorecard, root-cause hints and regression checks. No LLM judge. [Evaluating every stage →](https://aion7891.github.io/rag-titan/stage-evaluation/)
- **Easy to read, easy to change.** Short files, plain Python, and a docstring on every class. Swap any part by inheriting one base class.

## Install

```bash
pip install rag-titan
ollama pull gemma3:4b && ollama pull nomic-embed-text
```

The plain install has all seven RAG types, the SQLite store, every retriever,
the keyword, MMR and LLM rerankers, evaluation and the CLI. Four features need an
extra; `[all]` installs every one of them:

| Install | Adds |
|---|---|
| `pip install "rag-titan[tokens]"` | `CHUNKER=token` (tiktoken) |
| `pip install "rag-titan[chroma]"` | `VECTOR_STORE=chroma` |
| `pip install "rag-titan[qdrant]"` | `VECTOR_STORE=qdrant` |
| `pip install "rag-titan[rerank]"` | `RERANKER=cross_encoder` (sentence-transformers, PyTorch) |
| `pip install "rag-titan[okf]"` | reading Open Knowledge Format bundles (PyYAML) |
| `pip install "rag-titan[all]"` | all of the above |

`rerank` (and so `all`) brings PyTorch, a large download on Linux. For a smaller one,
install the CPU-only build first:
`pip install torch --index-url https://download.pytorch.org/whl/cpu`.

Needs Python 3.10+ and [Ollama](https://ollama.com/download). → [Full setup guide](https://aion7891.github.io/rag-titan/getting-started/)

## Quick start

```python
from rag_titan import RAGTitan

rag = RAGTitan(rag_type="simple")            # or "adaptive"
rag.index(["handbook.pdf", "policy.docx"])

print(rag.ask("How many leave days do I get?"))
# You get 20 paid leave days every year [chunk_0].

print(rag.run("How many leave days do I get?")["log"])   # every step it took
rag.evaluate("questions.json")                           # score it on your own test questions
```

Or from the terminal:

```bash
rag-titan ask --files handbook.pdf --question "How many leave days do I get?"
rag-titan ask --files handbook.pdf --question "How many leave days do I get?" --trace
```

## Evaluate on your own questions

Which chunker and which RAG type work best **for your documents**? Write a few
test questions, each naming the file (or page) that holds the answer, and compare
every combination in one command:

```bash
rag-titan evaluate --files docs/*.md --questions questions.json \
    --rag-type simple adaptive --chunker word paragraph
```

```text
setup                   Recall       MRR      nDCG  Answered     Steps     p50 s     p95 s
simple + word            1.000     1.000     1.000      100%       3.0      0.92      1.26
adaptive + word          1.000     1.000     1.000      100%       5.0      1.67      2.02
simple + paragraph       0.917     1.000     0.936      100%       3.0      0.64      0.81
adaptive + paragraph     1.000     1.000     0.987      100%       6.3      0.96      2.91

Questions to look at:
  simple + paragraph: q_006  recall 0.50  found ['remote_work.md']
```

Then see **why** one question went wrong. Here search found the right file, so
the problem is the answer step, not the chunker:

```text
$ rag-titan ask --files docs/*.md --question "Can I work from Spain for a month?" --trace
1. retrieve     7.47 ms  -> 3 chunks: chunk_2 remote_work.md (0.615), chunk_0 expenses.md (0.540), ...
2. rerank       0.04 ms  -> 2 chunks: chunk_2 remote_work.md (rerank 0.815), chunk_0 expenses.md (rerank 0.690)
3. generate   567.39 ms  -> "I don't know based on the available documents."
```

<p align="center">
  <a href="https://aion7891.github.io/rag-titan/evaluation/"><img src="https://cdn.jsdelivr.net/gh/aion7891/rag-titan@main/docs/assets/images/evaluation-flow.svg" alt="End-to-end evaluation: one index per chunker, every RAG type runs every question, the chunks given to the LLM are scored" width="100%"></a>
</p>

Real runs with `gemma3:4b` on the sample policies in `examples/sample_docs/`. Search-only scoring
(`--retrieval-only`, no LLM) and the Python API are in **[Evaluating RAG →](https://aion7891.github.io/rag-titan/evaluation/)**

## Generate and check golden data

To evaluate a RAG you need **golden data**: questions with the right answer and the passage that
proves it. Writing them by hand is slow. rag-titan writes them from your documents, checks them
with a second model, and lets two more models judge the set before you trust it:

<p align="center">
  <a href="https://aion7891.github.io/rag-titan/cookbook/generate-golden/"><img src="https://cdn.jsdelivr.net/gh/aion7891/rag-titan@main/docs/assets/images/golden-flow.svg" alt="How rag-titan makes golden data: a model writes 32 candidate questions from 3 documents, another model and code checks drop 23, golden.json keeps 8, two blind judges mark 6 pass and 2 fix, a person reviews, then rag-titan evaluate uses only judged records" width="100%"></a>
</p>

```bash
export LLM_PROVIDER=ollama LLM_MODEL=gemma3:4b
rag-titan golden --files docs/ --size 12 --verifier-model qwen3:4b    # 1. write and check
rag-titan golden judge golden.json --files docs/                      # 2. two blind judges
rag-titan golden review golden.json                                   # 3. you fix what they found
rag-titan evaluate --golden golden.json --files docs/ --require-validated judged
```

Or all of it in one command: `golden.json` is used again (or written), judged, checked against
your documents, and your RAG is scored on the questions the judges passed:

```bash
rag-titan evaluate --files docs/ --auto --judge
```

<p align="center">
  <a href="https://aion7891.github.io/rag-titan/cli/#from-documents-to-a-score-in-one-command"><img src="https://cdn.jsdelivr.net/gh/aion7891/rag-titan@main/docs/assets/images/auto-flow.svg" alt="rag-titan evaluate --auto: golden.json is used again or written, the documents are compared with its fingerprints, two models judge it, it says what it trusts and scores the RAG" width="100%"></a>
</p>

Or from Python:

```python
from rag_titan.evaluation import generate_golden, judge_golden
from rag_titan.llm import OllamaLLM

made = generate_golden(files=["docs/"], size=12,
                       llm=OllamaLLM("gemma3:4b"), verifier=OllamaLLM("qwen3:4b"))
judge_golden(made["path"], files=["docs/"],                # the golden.json it wrote
             judge=OllamaLLM("gemma4:latest"), reviewer=OllamaLLM("gemma3:4b"))
```

Every record of `golden.json` carries its evidence quote, and code checks each quote word for
word. In the real run above the judges caught a record whose answer left out that trips abroad
also need the finance office's approval. The model that checked it while writing had let it
through. Tell it what matters with a brief: `rag-titan golden brief --files docs/` writes one to
edit (who asks, what to focus on, what to skip), and `--brief golden-brief.md` uses it.
`rag-titan golden score golden.json` then says, by code, whether the set is good enough to
trust a score (question types, slice sizes, judged share, answer keys, the brief's risks) and
what to add; `golden critical` marks the questions a release must pass
(`evaluate --fail-on-critical`), and `golden split` keeps a test part aside.
`golden suggest` has a model propose other wordings of each fact ("one day" for "24 hours") and
claims only a wrong answer makes ("48 hours"); you accept them in `golden review`, and code
scores them. `golden distractors` adds look-alikes for a reranking score, and
`golden from-report` writes new tests where a report says your RAG broke.

| See it run | Read |
|---|---|
| From documents to a score in one command: `evaluate --auto --judge` | [Command line →](https://aion7891.github.io/rag-titan/cli/#from-documents-to-a-score-in-one-command) |
| Generate a golden set in 3 steps, from the command line or Python | [Recipe 8: Generate a golden set →](https://aion7891.github.io/rag-titan/cookbook/generate-golden/) |
| Two blind models judge every record, and how accurate they are | [Judge your golden set →](https://aion7891.github.io/rag-titan/golden-judge/) |
| Steer what is asked: who asks, focus, skip, out of scope | [Write a brief →](https://aion7891.github.io/rag-titan/golden-brief/) |
| Is the set good enough? A score by code, critical questions, a held-out test part | [Score your golden set →](https://aion7891.github.io/rag-titan/golden-score/) |
| Exact answer keys, evidence sizes, distractors, new tests from a report | [Richer answer keys →](https://aion7891.github.io/rag-titan/golden-answer-keys/) |
| Every argument and check of the generator | [Golden generation reference →](https://aion7891.github.io/rag-titan/golden-generation/) |

## Evaluate every stage of any RAG system

A wrong answer does not say **which part** failed. Pass what each stage of your pipeline
produced, plus the right answers, and every stage is scored on its own. It works for any RAG
system, uses no LLM judge and needs no extra dependencies:

<p align="center">
  <a href="https://aion7891.github.io/rag-titan/cookbook/"><img src="https://cdn.jsdelivr.net/gh/aion7891/rag-titan@main/docs/assets/images/eval-flow.svg" alt="Evaluate any RAG: your logs and golden labels go into rag-titan evaluate, which scores every stage and names the first failing stage" width="100%"></a>
</p>

**Already have a RAG and only want to evaluate it?** Follow the steps in the
**[Evaluation cookbook →](https://aion7891.github.io/rag-titan/cookbook/#choose-your-path)**

```python
from rag_titan.evaluation import RAGEvaluator

report = RAGEvaluator(k=5).evaluate(
    chunks=chunks,        # what your chunker produced
    queries=queries,      # per question: gold labels + retrieved ids, context, answer, latency
    document_text=text,   # optional: more metrics when given
)
print(report["scorecard"]["overall"]["score"])          # 0 to 100
print(report["root_causes"]["first_failing_stage"])     # e.g. "retrieval"
```

```bash
rag-titan evaluate --input data.json --baseline last_report.json --fail-on-regression
```

```text
| Pipeline stage       | Score / 100 | Rating    | Measurement coverage |
|----------------------|------------:|-----------|---------------------:|
| Document preparation |        97.6 | Excellent |                  74% |
| Semantic indexing    |        98.4 | Excellent |                 100% |
| Information search   |        79.4 | Good      |                 100% |
| Search ordering      |        89.7 | Very Good |                 100% |
| Answer context       |        92.3 | Excellent |                 100% |
| Answer quality       |       100.0 | Excellent |                 100% |
| User experience      |       100.0 | Excellent |                 100% |
```

<p align="center">
  <a href="https://aion7891.github.io/rag-titan/stage-evaluation/"><img src="https://cdn.jsdelivr.net/gh/aion7891/rag-titan@main/docs/assets/images/evaluation-architecture.svg" alt="Evaluation architecture: your data, RAGEvaluator with one evaluator per stage, the scorecard and the reports" width="100%"></a>
</p>

**Which questions fail, and why?** Add `--golden` and the report says how sure each number is,
gives every failed question a cause (`RETRIEVAL_MISS`, `RERANK_DROP`, `HALLUCINATION`, ...), shows
where answers are lost stage by stage, and flags the kind of question that fails most:

```bash
rag-titan evaluate --input data.json --golden golden.json     # or --files docs/*.md --golden ...
```

```text
Task success 0.80 [0.74 to 0.84]  (177 of 222)

Where answers are lost (210 answerable questions)
  chunking 1.00 -> retrieval 0.79 -> reranking 1.00 -> context 1.00 -> generation 1.00

Weakest areas
  1. topic=Paris office: 30 of 40 fail as RETRIEVAL_MISS (...)
```

Real output of a recipe with a planted fault: **[Find where it fails →](https://aion7891.github.io/rag-titan/cookbook/weakness-map/)**

**Your own RAG, in one call.** Give a function that answers a question and returns what it
found (text is enough, no chunk ids), or its logs:

```python
from rag_titan.evaluation import evaluate_any

report = evaluate_any(my_rag, "golden.json", files=["docs/"])   # LangChain, LlamaIndex, HTTP, ...
```

```bash
rag-titan evaluate --runs logs.jsonl --golden golden.json --files docs/   # or score its logs
rag-titan compare top1.json top3.json --names top-1 top-3               # better, or noise?
```

See **[Evaluate your own RAG →](https://aion7891.github.io/rag-titan/cookbook/any-rag/)**.

Using rag-titan itself? `rag.evaluate_stages(files, "golden.json")` collects the data for you.
Your own RAG? `rag-titan golden` drafts your golden questions and `build_dataset()` turns your
logs into the data file, see **[Evaluate your own RAG →](https://aion7891.github.io/rag-titan/cookbook/any-rag/)**.
No questions yet? See **[Generate and check golden data](#generate-and-check-golden-data)** above.
Every formula is on the **[Evaluation metrics →](https://aion7891.github.io/rag-titan/evaluation-metrics/)** page,
and the guide is **[Evaluating every stage →](https://aion7891.github.io/rag-titan/stage-evaluation/)**

## Supported RAG types

**rag-titan supports 7 RAG types.** Pick one with `rag_type`. Every type has `answer()`, and
`run()` that also returns every step it took ([see the steps](https://aion7891.github.io/rag-titan/rag-types/#seeing-every-step-run)):

| Status | RAG type | How it works | Best for | LLM calls |
|---|---|---|---|---|
| ✅ Available | [**Simple RAG**](https://aion7891.github.io/rag-titan/rag-types/#simple-rag-simple)<br>`rag_type="simple"` | Retrieve → Rerank → Generate | Fast answers to clear questions | 1 |
| ✅ Available | [**Adaptive RAG**](https://aion7891.github.io/rag-titan/rag-types/#adaptive-rag-adaptive)<br>`rag_type="adaptive"` | Route → Retrieve → Check evidence → Rewrite & retry | Mixed questions, fewer wrong answers | 2–5 |
| ✅ Available | [**Parent-Child RAG**](https://aion7891.github.io/rag-titan/rag-types/#parent-child-rag-parent_child)<br>`rag_type="parent_child"` | Retrieve small chunks → Rerank → Expand to their sections → Generate | Answers that span a section | 1 |
| ✅ Available | [**HyDE RAG**](https://aion7891.github.io/rag-titan/rag-types/#hyde-rag-hyde)<br>`rag_type="hyde"` | Write a made-up answer → Search with it and the question → Fuse → Generate | Questions worded unlike the documents | 2 |
| ✅ Available | [**RAG-Fusion**](https://aion7891.github.io/rag-titan/rag-types/#rag-fusion-rag_fusion)<br>`rag_type="rag_fusion"` | Write rewordings → Search each and the question → Fuse → Generate | Questions worded unlike the documents | 2 |
| ✅ Available | [**Corrective RAG**](https://aion7891.github.io/rag-titan/rag-types/#corrective-rag-corrective)<br>`rag_type="corrective"` | Retrieve → Grade each chunk → Keep, or rewrite & search again → Keep key sentences → Generate | Weak or off-topic search results | 3–5 |
| ✅ Available | [**Iterative RAG**](https://aion7891.github.io/rag-titan/rag-types/#iterative-rag-iterative)<br>`rag_type="iterative"` | Retrieve → Think: what is missing? → Search again → … → Generate | Questions that need two hops | 2–4 |

```python
from rag_titan import RAG_TYPES
print(RAG_TYPES)        # ['simple', 'adaptive', 'parent_child', 'hyde', 'rag_fusion', 'corrective', 'iterative']
```

Every type can be tuned (`TOP_K`, `TOP_N`, retriever, reranker, ...) and has its own [playground page](https://aion7891.github.io/rag-titan/rag-playground/) with knobs.

**Coming next** (not available yet): Self-RAG · Graph RAG · Agentic RAG. → [Roadmap](https://aion7891.github.io/rag-titan/roadmap/)

> Also included: a tool-calling [agent](https://aion7891.github.io/rag-titan/agents/) loop. It's a separate feature, not a `rag_type`.

<p align="center">
  <a href="https://aion7891.github.io/rag-titan/rag-types/"><img src="https://cdn.jsdelivr.net/gh/aion7891/rag-titan@main/docs/assets/images/simple-rag.svg" alt="Simple RAG: retrieve, rerank, generate, with example scores" width="100%"></a>
</p>

<p align="center">
  <a href="https://aion7891.github.io/rag-titan/rag-types/"><img src="https://cdn.jsdelivr.net/gh/aion7891/rag-titan@main/docs/assets/images/adaptive-rag.svg" alt="Adaptive RAG: route, check evidence, rewrite and retry" width="100%"></a>
</p>

<p align="center">
  <a href="https://aion7891.github.io/rag-titan/rag-types/#parent-child-rag-parent_child"><img src="https://cdn.jsdelivr.net/gh/aion7891/rag-titan@main/docs/assets/images/parent-child-rag.svg" alt="Parent-Child RAG: search small chunks, answer with the whole section" width="100%"></a>
</p>

<p align="center">
  <a href="https://aion7891.github.io/rag-titan/rag-types/#hyde-rag-hyde"><img src="https://cdn.jsdelivr.net/gh/aion7891/rag-titan@main/docs/assets/images/hyde-rag.svg" alt="HyDE RAG: search with a made-up answer, answer from real chunks" width="100%"></a>
</p>

<p align="center">
  <a href="https://aion7891.github.io/rag-titan/rag-types/#rag-fusion-rag_fusion"><img src="https://cdn.jsdelivr.net/gh/aion7891/rag-titan@main/docs/assets/images/rag-fusion-rag.svg" alt="RAG-Fusion: several rewordings, one fused list" width="100%"></a>
</p>

<p align="center">
  <a href="https://aion7891.github.io/rag-titan/rag-types/#corrective-rag-corrective"><img src="https://cdn.jsdelivr.net/gh/aion7891/rag-titan@main/docs/assets/images/corrective-rag.svg" alt="Corrective RAG: grade every chunk, search again when the evidence is weak" width="100%"></a>
</p>

<p align="center">
  <a href="https://aion7891.github.io/rag-titan/rag-types/#iterative-rag-iterative"><img src="https://cdn.jsdelivr.net/gh/aion7891/rag-titan@main/docs/assets/images/iterative-rag.svg" alt="Iterative RAG: search, think about what is missing, search again" width="100%"></a>
</p>

## Prebuilt RAG Implementations

### ⚖️ [Sakhi — Multilingual Legal Reasoning RAG](./examples/sakhi)
Located in [`examples/sakhi`](./examples/sakhi):
- **Domain**: Legal advisory, rights education, and statutory citation across 40+ Indian Acts.
- **Workflow Engine**: **LangGraph** StateGraph featuring intent understanding, slang normalization, 3-way multi-angle query rewrites, and score-filtered retrieval.
- **Embeddings**: `qwen/qwen3-embedding-8b` (OpenRouter API) with 4,096-dimensional multilingual embeddings.
- **Vector Database**: **ChromaDB** with HNSW indexing.
- **Fast Reasoning**: **Groq Cloud** running `openai/gpt-oss-120b`.
- **Client & Server**: **FastAPI** backend + **React 19 / Vite 6** dark glassmorphic chat interface.

Check out the full walkthrough: [Sakhi Architecture & Quickstart](./examples/sakhi/README.md).

## Explore the docs

Click any picture to open its page.

<table>
  <tr>
    <td width="50%" valign="top">
      <a href="https://aion7891.github.io/rag-titan/rag-playground/"><img src="https://cdn.jsdelivr.net/gh/aion7891/rag-titan@main/docs/assets/images/rag-playground.png" alt="RAG playground: the same question with paragraph and word chunks, side by side, on live flow diagrams"></a>
      <p><b><a href="https://aion7891.github.io/rag-titan/rag-playground/">RAG playground</a></b><br>Run the RAG types in your browser and watch every step light up.</p>
    </td>
    <td width="50%" valign="top">
      <a href="https://aion7891.github.io/rag-titan/playground/"><img src="https://cdn.jsdelivr.net/gh/aion7891/rag-titan@main/docs/assets/images/playground.png" alt="Chunk playground: tricky sentences split by the sentence chunker"></a>
      <p><b><a href="https://aion7891.github.io/rag-titan/playground/">Chunk playground</a></b><br>Paste your text and watch the chunkers cut it, live in the browser.</p>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <a href="https://aion7891.github.io/rag-titan/evaluation/"><img src="https://cdn.jsdelivr.net/gh/aion7891/rag-titan@main/docs/assets/images/evaluation-flow.svg" alt="End-to-end evaluation flow"></a>
      <p><b><a href="https://aion7891.github.io/rag-titan/evaluation/">Evaluating RAG</a></b><br>Compare any chunker with any RAG type on your own questions.</p>
    </td>
    <td width="50%" valign="top">
      <a href="https://aion7891.github.io/rag-titan/chunking/"><img src="https://cdn.jsdelivr.net/gh/aion7891/rag-titan@main/docs/assets/images/fixed-chunkers.svg" alt="One sentence chunked by characters, words and tokens"></a>
      <p><b><a href="https://aion7891.github.io/rag-titan/chunking/">Chunking methods</a></b><br>All 10 chunkers explained, with formulas and diagrams.</p>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <a href="https://aion7891.github.io/rag-titan/cookbook/generate-golden/"><img src="https://cdn.jsdelivr.net/gh/aion7891/rag-titan@main/docs/assets/images/golden-flow.svg" alt="Golden data: written from your documents, checked by a second model, judged by two more"></a>
      <p><b><a href="https://aion7891.github.io/rag-titan/cookbook/generate-golden/">Generate golden data</a></b><br>Questions, answers and evidence written from your documents, checked and judged.</p>
    </td>
    <td width="50%" valign="top">
      <a href="https://aion7891.github.io/rag-titan/golden-judge/"><img src="https://cdn.jsdelivr.net/gh/aion7891/rag-titan@main/docs/assets/images/judge-flow.svg" alt="How the golden judge checks a record: code first, two blind judges, an adjudicator"></a>
      <p><b><a href="https://aion7891.github.io/rag-titan/golden-judge/">Judge your golden set</a></b><br>Two blind models check every record; code checks every quote.</p>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <a href="https://aion7891.github.io/rag-titan/building-blocks/"><img src="https://cdn.jsdelivr.net/gh/aion7891/rag-titan@main/docs/assets/images/indexing.svg" alt="Indexing pipeline"></a>
      <p><b><a href="https://aion7891.github.io/rag-titan/building-blocks/">Building blocks</a></b><br>Load → chunk → embed → store, with the data at every step.</p>
    </td>
    <td width="50%" valign="top">
      <a href="https://aion7891.github.io/rag-titan/extending/"><img src="https://cdn.jsdelivr.net/gh/aion7891/rag-titan@main/docs/assets/images/architecture.svg" alt="Swappable architecture"></a>
      <p><b><a href="https://aion7891.github.io/rag-titan/extending/">Extending rag-titan</a></b><br>Add your own LLM, vector store, chunker or RAG type.</p>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <a href="https://aion7891.github.io/rag-titan/agents/"><img src="https://cdn.jsdelivr.net/gh/aion7891/rag-titan@main/docs/assets/images/agent.svg" alt="Agent loop"></a>
      <p><b><a href="https://aion7891.github.io/rag-titan/agents/">Agents</a></b><br>Let the LLM call your Python functions as tools.</p>
    </td>
    <td width="50%" valign="top">
      <a href="https://aion7891.github.io/rag-titan/cli/"><img src="https://cdn.jsdelivr.net/gh/aion7891/rag-titan@main/docs/assets/images/cli.svg" alt="Command line demo"></a>
      <p><b><a href="https://aion7891.github.io/rag-titan/cli/">Command line</a></b><br><code>rag-titan ask</code> (with <code>--trace</code>), <code>chat</code> and <code>evaluate</code>.</p>
    </td>
  </tr>
</table>

| I want to... | Read |
|---|---|
| Install it and ask my first question | [Getting started](https://aion7891.github.io/rag-titan/getting-started/) |
| Pick the right RAG type | [RAG types](https://aion7891.github.io/rag-titan/rag-types/) |
| Pick the right chunker | [Chunking methods](https://aion7891.github.io/rag-titan/chunking/) |
| Run RAG types in my browser and watch each step | [RAG playground](https://aion7891.github.io/rag-titan/rag-playground/) |
| Try the chunkers on my own text | [Chunk playground](https://aion7891.github.io/rag-titan/playground/) |
| Compare chunkers and RAG types on my questions | [Evaluating RAG](https://aion7891.github.io/rag-titan/evaluation/) |
| Generate golden questions from my documents, then judge them | [Generate a golden set](https://aion7891.github.io/rag-titan/cookbook/generate-golden/), [Judge it](https://aion7891.github.io/rag-titan/golden-judge/) |
| Evaluate the RAG I already built, step by step | [Evaluation cookbook](https://aion7891.github.io/rag-titan/cookbook/) |
| Score every stage of any RAG pipeline | [Evaluating every stage](https://aion7891.github.io/rag-titan/stage-evaluation/) |
| Look up a metric and its formula | [Evaluation metrics](https://aion7891.github.io/rag-titan/evaluation-metrics/) |
| See why an answer went wrong | [Seeing every step](https://aion7891.github.io/rag-titan/rag-types/#seeing-every-step-run) |
| Change models, chunk size or reranker | [Configuration](https://aion7891.github.io/rag-titan/configuration/) |
| See every class and method | [API reference](https://aion7891.github.io/rag-titan/api/core/) |

## Contributing

Contributions are welcome! Read [CONTRIBUTING.md](https://github.com/aion7891/rag-titan/blob/main/CONTRIBUTING.md) to get set up. The tests run without Ollama.

## License

[MIT](https://github.com/aion7891/rag-titan/blob/main/LICENSE) © Kumar Nishant
