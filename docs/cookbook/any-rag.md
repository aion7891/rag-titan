# 4. Evaluate your own RAG

**Goal:** evaluate the RAG you already have, whatever it is built with: LangChain,
LlamaIndex, your own code, an HTTP service, or yesterday's logs. **Requirements:** the
installation from [recipe 1](first-evaluation.md) (rag-titan 0.16.1 or later for the
one-call way), golden questions ([recipe 6](golden-set.md)) and your documents.

There are two ways:

| Way | You give rag-titan | Best when |
|---|---|---|
| **One call** (`evaluate_any`) | a function that answers a question | you can call your RAG from Python, or you have its logs |
| **A data file** (`build_dataset`) | a JSON file of chunks, ids and labels you build | you want full control of every input |

!!! tip "Want the whole path on one page?"
    [The complete guide](complete-guide.md) goes from preparing documents to
    chunking and embedding scores, with a small RAG you can run.

## What you will see

![Evaluating a stand-in RAG with one call, twice, and comparing the two setups](../assets/images/eval-terminal/any-rag.svg)

The terminal replays the **real output** of this recipe's commands, on the starter kit's
`any-rag/` folder: a stand-in RAG over six office policies and 72 golden questions.

## 1. One call: `evaluate_any`

Write a function that answers one question and says what it found. Return the answer
text, or a dict:

```python
from rag_titan.evaluation import evaluate_any

def my_rag(question):
    hits = my_search(question, top_k=3)                 # your retriever
    return {
        "answer": my_llm(question, hits),               # your model
        "retrieved": [{"text": h.text, "doc_id": h.source} for h in hits],
        "context": [{"text": h.text, "doc_id": h.source} for h in hits],
    }

report = evaluate_any(my_rag, "golden.json", files=["documents/"])
```

rag-titan asks every golden question, **finds each returned passage in your documents**
(text is enough: no chunk ids needed, and spacing may differ), scores every stage your
RAG shows, and prints the [analysis](weakness-map.md). Try it with the kit:

```bash
cd rag-titan-cookbook/any-rag
python evaluate_my_rag.py --top-k 3 --output top3.json
```

```text
Overall 81 / 100 (Very Good)  [79 to 82]      72 questions
Task success 1.00 [0.95 to 1.00]  (72 of 72)

Where answers are lost (66 answerable questions)
  retrieval 1.00 -> context 1.00 -> generation 1.00

No question failed.

Right or wrong was decided by word matching for 66 of 72 questions (no judge model).
Not checked, the pipeline gave no data: chunking, reranking.
```

`evaluate_my_rag.py` is these lines around `evaluate_any()`; `my_rag.py` is the stand-in
RAG, which returns passages as text with their file name, never ids.

Now a weaker setup, with only the best passage:

```bash
python evaluate_my_rag.py --top-k 1 --output top1.json
```

```text
Overall 45 / 100 (Needs Improvement)  [38 to 52]      72 questions
Task success 0.42 [0.31 to 0.53]  (30 of 72)

Where answers are lost (66 answerable questions)
  retrieval 0.36 -> context 1.00 -> generation 1.00
  most lost at retrieval: 42 of 42 lost questions; a perfect retrieval would lift
      success to 1.00

Weakest areas
  1. task_type=multi_hop: 30 of 30 fail as RETRIEVAL_PARTIAL
       try: search more than once, or search several rewrites of the question
           (rag_type="iterative" or "rag_fusion")
  2. task_type=fact: 12 of 36 fail as RETRIEVAL_MISS
       try: add keyword search, rewrite the question, or return more results
           (retriever="hybrid", rag_type="rag_fusion", or a larger top_k)

Right or wrong was decided by word matching for 66 of 72 questions (no judge model).
Not checked, the pipeline gave no data: chunking, reranking.
```

One passage cannot hold two offices: every comparison question loses half its evidence
(`RETRIEVAL_PARTIAL`), and the map suggests searching more than once.

## 2. What to return

Only `answer` is required. Every key you add lets one more stage be scored:

| Your function returns | Stages scored |
|---|---|
| `"answer"` (or just the answer text) | answers, end to end |
| + `"context"`: the passages the model was given | + context, and whether the answer sticks to it |
| + `"retrieved"`: what search returned, best first | + retrieval, and a failure code down to retrieval |
| + `"reranked"`: the same after reranking | + reranking |
| + `chunks(doc_ids)` on a `RagAdapter` (see 4) | + chunking |
| a rag-titan pipeline: `evaluate_any(RAGTitan(...), golden, files=...)` | every stage, embeddings too |

A passage is `{"text", "doc_id"}`, `{"id", "text"}` or just its text; `score` and
`metadata` are allowed and ignored. You may also return `"abstained"` (True when the
system declined), `"citations"`, `"latency_ms"`, `"retrieval_latency_ms"`,
`"generation_latency_ms"`, `"cost_usd"` and `"total_tokens"`. A misspelt key is an error
that lists the right names. A stage you do not return is skipped and listed as *not
checked*, never guessed.

## 3. Connect your framework

These are shapes, not dependencies: rag-titan does not install or import any framework.

=== "LangChain-style"

    ```python
    def run(question):
        docs = retriever.invoke(question)
        answer = chain.invoke({"question": question, "context": docs})
        passages = [{"text": d.page_content, "doc_id": d.metadata.get("source")} for d in docs]
        return {"answer": answer, "retrieved": passages, "context": passages}
    ```

=== "LlamaIndex-style"

    ```python
    def run(question):
        response = query_engine.query(question)
        nodes = [{"id": n.node.node_id, "text": n.node.get_content(),
                  "doc_id": n.node.metadata.get("file_name")} for n in response.source_nodes]
        return {"answer": str(response), "retrieved": nodes, "context": nodes}
    ```

=== "An HTTP service"

    ```python
    import requests

    def run(question):
        reply = requests.post(URL, json={"query": question}, timeout=60).json()
        return {"answer": reply["answer"],
                "context": [{"text": s["text"], "doc_id": s["source"]} for s in reply["sources"]]}
    ```

=== "A rag-titan pipeline"

    ```python
    from rag_titan import RAGTitan

    report = evaluate_any(RAGTitan("hyde"), "golden.json", files=["documents/"])
    ```

Then `evaluate_any(run, "golden.json", files=["documents/"])`. A document's id is its file
name (`"hr.md"`); give the same name in `doc_id`.

## 4. Big collections, errors and speed

```python
report = evaluate_any(run, "golden.json",
                      documents=fetch_text,      # doc_id -> text: asked only for documents that matter
                      workers=8)                 # ask 8 questions at a time (slow models, services)
```

- **Millions of documents:** give `documents=` a function. It is called only for the
  documents that hold gold evidence or that your RAG named in a `doc_id`. Evidence must
  then name its document: `{"doc_id", "start", "end", "quote"}`.
- **A question that fails** (a timeout, a server error) is recorded with its error in
  `report["errors"]` and counted as failed; the other questions go on.
- **Passages that cannot be found** in the documents are listed in `report["warnings"]`
  and count as not gold.
- **Chunking.** The passages your RAG returned are only a few of its chunks, so they cannot
  show whether a boundary cut the evidence: that stage is skipped. To have it scored, give
  your chunks of the gold documents:

    ```python
    from rag_titan.evaluation import RagAdapter

    class MyRag(RagAdapter):
        def run(self, question):
            ...                                   # as above
        def chunks(self, doc_ids):                # asked once, for the gold documents only
            return [{"id": c.id, "text": c.text, "doc_id": c.source}
                    for c in my_index.chunks_of(doc_ids)]
    ```

- **Unchecked golden questions** are used, and the report says how many a person checked.
  `require_validated` chooses how checked they must be:

    | Value | A question is used when |
    |---|---|
    | `True` | a person validated it (`"validated": true`) |
    | `"batch"` | ... or an audit of its batch found at most 10% errors (95% bound) |
    | `"judged"` | ... or the [golden judge](../golden-judge.md) passed it |
    | `"auto"` | ... or the generator accepted it (confidence 0.9 or more) |
    | `False` (default) | always |

    On the command line: `rag-titan evaluate --golden golden.json --files docs/
    --require-validated auto` (`yes`, `batch`, `judged` or `auto`).

## 5. Only have logs?

Write one JSON object per question and line, and map your field names with `--rename`:

```bash
python my_rag.py --log logs.jsonl
rag-titan evaluate --runs logs.jsonl --golden golden.json --files documents --rename query=question response=answer docs=retrieved --output logs-report.json --k 3
```

```text
Reports saved: logs-report.json and logs-report.md
Overall 81 / 100 (Very Good)  [79 to 82]      72 questions
Task success 1.00 [0.95 to 1.00]  (72 of 72)

Where answers are lost (66 answerable questions)
  retrieval 1.00 -> context 1.00 -> generation 1.00

No question failed.
...
```

The same RAG, scored from its log, gets exactly the score of the live run. A log line needs
the question's `id` or its `question` text; golden questions without a logged run are left
out and named. In Python: `evaluate_logs(runs_from_jsonl(path, rename={...}), golden, files=...)`.

## 6. Compare two setups

```bash
rag-titan compare top1.json top3.json --names top-1 top-3
```

```text
                                        top-1     top-3   difference                 verdict
task_success                            0.417     1.000   +0.583 [+0.458 to +0.694]  top-3 better
overall_score                            45.5      80.7   +35.2                      
retrieval.recall_at_k                   0.591     1.000   +0.409 [+0.326 to +0.485]  top-3 better
retrieval.mrr_at_k                      0.818     0.909   +0.091 [+0.045 to +0.144]  top-3 better
augmentation.context_recall             0.591     1.000   +0.409 [+0.326 to +0.485]  top-3 better
generation.answer_f1                    0.368     0.853   +0.485 [+0.364 to +0.597]  top-3 better
generation.required_fact_coverage       0.364     1.000   +0.636 [+0.515 to +0.742]  top-3 better
end_to_end.p95_latency_ms                55.0      85.0   +30.0                      slower
By answerable (pass rate change, slices of 30+ questions): answerable +0.64
By task_type (pass rate change, slices of 30+ questions): multi_hop +1.00, fact +0.33
Task success, McNemar on 72 shared questions: p < 0.001
```

Both setups answered the same questions, so each metric is compared **question by
question**. The verdict names the better setup only when the whole range of the
difference is on one side of zero, and says *within noise* otherwise. Latency and cost
have no per-question values, so only their direction is given. Here top-3 is better on
every quality metric and slower: a trade-off you can now see and decide on. In Python:
`compare_reports(a, b, names=[...])` (`rag_titan.evaluation.analysis`).

!!! note "A stand-in latency"
    `my_rag.py` reports a made-up latency (40 ms plus 15 ms per passage), so the comparison
    shows a trade-off. A real system reports its own timings.

## 7. The data-file route

Build the evaluation input yourself when you want full control of every chunk, id and
label. This is how evaluation worked before `evaluate_any`, and it still gives the most
inputs (chunk vectors, size limits, structural blocks: see
[every stage](../stage-evaluation.md)).

![Evaluating a minimal file of your own logs](../assets/images/eval-terminal/own-rag.svg)

### Start with the smallest useful dataset

Download [minimal.json](../assets/cookbook/minimal.json), or save the following as
`minimal.json` in your working folder. This is the complete runnable file:

```json
{
  "chunks": [
    {"id": "c1", "text": "Employees get 25 days of annual leave."}
  ],
  "queries": [
    {
      "id": "q1",
      "expected_chunk_ids": ["c1"],
      "retrieved_ids": ["c1"],
      "context_ids": ["c1"],
      "answer": "Employees get 25 days of annual leave.",
      "expected_answer": "Employees get 25 days of annual leave."
    }
  ]
}
```

```bash
rag-titan evaluate --input minimal.json --output minimal-report.json --k 1
python inspect_report.py minimal-report.json
```

`inspect_report.py` comes with the [starter kit](../assets/cookbook/inspect_report.py);
it is not part of the pip package. Without it, open `minimal-report.md` instead.

Retrieval recall and answer F1 are **1.0**. Citation precision is **not measured**
because this file does not provide citations. Expect a provisional overall report:
there is much less measurement coverage than in the full starter example.

### Map your actual logs

| Your system records | Evaluation key | Important detail |
|---|---|---|
| Every relevant indexed passage | `chunks` with `id` and `text` | Include gold chunks even if retrieval missed them |
| A stable question identifier | `queries[].id` | Unique per query; use the same IDs across comparisons |
| Search results in ranked order | `retrieved_ids` | Highest-ranked first, before reranking |
| Reranker output in ranked order | `reranked_ids` | Omit if there is no reranker |
| Chunks actually put into the prompt | `context_ids` | These may differ from search results |
| The actual generated text | `answer` | Do not replace it with your ideal answer |
| Human-reviewed reference answer | `expected_answer` | Supplies the target for answer metrics |
| Relevant chunk IDs | `expected_chunk_ids` | These are gold labels, not copied search results |
| Actual citation IDs / desired IDs | `citations` / `expected_citations` | Use IDs matching the chunks |
| Stage durations | `retrieval_latency_ms`, `generation_latency_ms` | Use milliseconds and the right stage |
| Total duration, cost and token usage | `latency_ms`, `cost_usd`, `total_tokens` | Measure them; leave unknown values absent |

A retrieved ID is an **observation**; an expected ID is a **label**. Copying retrieved
IDs into `expected_chunk_ids` would make a failed search appear correct. Likewise,
`verified_claims` and `task_success` are supplied judgements, not judgements the
package magically generates.

### Build the data file with `build_dataset()`

You do not have to write the conversion yourself. Rename your log fields to the keys
in the table above, then let `build_dataset()` join them with your
[golden questions](golden-set.md). Save this as `make_data.py`:

```python
import json
from pathlib import Path

from rag_titan.evaluation import build_dataset

logs = json.loads(Path("my_rag_logs.json").read_text(encoding="utf-8"))

# one run per question: what YOUR RAG did, under rag-titan's names
runs = [{"question": run["question"],
         "retrieved_ids": run["hits"],
         "context_ids": run["hits"],
         "answer": run["answer"],
         "retrieval_latency_ms": run["search_ms"],
         "generation_latency_ms": run["llm_ms"]} for run in logs["runs"]]

data = build_dataset(
    chunks=logs["chunks"],                      # [{"id": "p1", "text": "..."}, ...]
    runs=runs,
    golden="golden.json",                       # reviewed: "validated": true
    documents={"travel_policy.md": Path("travel_policy.md").read_text(encoding="utf-8")},
)
Path("my-data.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
```

```bash
python make_data.py
rag-titan evaluate --input my-data.json --output report.json --k 3
```

`build_dataset()` does the error-prone parts for you:

| It does | Why it matters |
|---|---|
| Finds where every chunk sits in its document | Context, evidence and coverage metrics need positions |
| Copies `expected_answer`, `required_facts`, quotes from `golden.json` | Labels come from a person, never from your RAG |
| Works out `expected_chunk_ids` from the evidence quotes | No hand-made id lists |
| Turns markers like `[p1]` in the answer into `citations` | The original stays in `raw_answer` |
| Refuses unreviewed golden questions and unknown keys | A typo or an unchecked label fails loudly |

On the travel-policy example from the new-user test, the same logs went from
**32% to 59% measurement coverage** with `build_dataset()`. The first failing stage
also became **chunking**: that RAG never indexed the document's title line, so 3 of
103 words are missing from every chunk. Only the document text can reveal that.

### Evaluate the data file from Python

Save this as `evaluate_my_logs.py` next to `minimal.json`:

```python
import json
from pathlib import Path

from rag_titan.evaluation import RAGEvaluator, ReportManager
from rag_titan.evaluation.reports import summary_text

data = json.loads(Path("minimal.json").read_text(encoding="utf-8"))
report = RAGEvaluator(k=1).evaluate(**data)

manager = ReportManager()
manager.save_json(report, "my-report.json")
manager.save_markdown(report, "my-report.md")
print(summary_text(report))
```

```bash
python evaluate_my_logs.py
```

Replace the content of `minimal.json` with your real observations and independently
reviewed labels. To evaluate many questions, append records to `queries`; keep one
entry per unique chunk in `chunks`.

## 8. Add measurements gradually

You do not need to implement everything at once:

1. **Retrieval:** chunk text, ranked IDs and expected IDs.
2. **Context and answers:** actual context IDs, answers and reference answers.
3. **Citations:** actual citation IDs and reviewed expected IDs.
4. **Chunking:** source documents, character offsets and expected evidence.
5. **Embeddings:** actual chunk/query vectors and index membership.
6. **Operations:** stage latency, end-to-end latency, cost and token usage.

For multiple documents, use `documents: {"handbook.md": "...", "expenses.md": "..."}`
and a matching `doc_id` on each chunk. `start` and `end` are character offsets into
that document, with `end` excluded. Do not mix token indices with character offsets.
See the complete [stage input format](../stage-evaluation.md) before adding these fields.

!!! warning "Keep missing data honest"
    Omit unavailable measurements instead of setting them to zero. A missing
    reference answer should not be an empty reference string. A missing latency
    should not be zero milliseconds. `None`/`null` in a report means “not measured”.

## 9. Why is a value null?

`null` never means zero and never means "no LLM": rag-titan uses **no LLM judge** at
all. A metric is null when its input is missing. The terminal summary lists what is
missing under **Not measured**; this table says what to add.

| Null in the report | Add this | You have it if... |
|---|---|---|
| Context precision/recall/sufficiency, token recall, evidence completeness, coverage | `documents` + chunk positions + `expected_evidence` | You have the document text: `build_dataset()` adds all three |
| Semantic indexing, semantic cohesion | `embeddings` (chunk and query vectors) | Your RAG embeds text: log the vectors |
| Search ordering (reranking) | `reranked_ids` | You have a reranker; otherwise null is correct |
| Task success, claim support | `task_success`, `verified_claims` per query | A person judged the answers |
| Abstention accuracy | A question with `"answerable": false` and `abstained` | You test questions the documents cannot answer |
| End-to-end latency, cost, tokens | `latency_ms`, `cost_usd`, `total_tokens` | Your logs record them |
| Size compliance, context budget | `size_limits`, `max_context_tokens` | You have rules for chunk size or prompt size |

## 10. Generate a command for your files

<div class="cb-command" data-input="minimal.json" data-output="my-report.json">
<p>Without JavaScript, use: <code>rag-titan evaluate --input minimal.json --output my-report.json --k 3</code>.</p>
</div>

When evaluating a new run, save its input data as well as its report. That lets you
reproduce a score without rerunning an expensive model and inspect individual
failures later.

**Next:** [prepare better gold labels](golden-set.md),
[find where it fails](weakness-map.md) and [compare against a baseline](regressions.md).
