# Changelog

All notable changes to this project are written here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/)
and the project uses [Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.16.8] - 2027-01-01

Richer answer keys: each golden question can say which other wordings of a fact count and
which wrong claims make an answer fail. A model suggests them, a person accepts them, and the
reviewer's name and date are kept. Three more tests the set could not express before: evidence
sizes, tables and lists kept whole, and look-alike passages that must rank below the gold. A
report's failed questions turn into new drafts. Nothing new to install; older golden files and
reports load and score the same.

### Added
- **Fact variants and forbidden claims** in a golden record: `fact_variants` ({fact: [other
  wordings]}) and `forbidden_claims` (a list). `required_facts` stays a list of texts.
  - Required fact coverage counts a variant. A forbidden claim in the answer fails it with the
    new failure code `FORBIDDEN_CLAIM`, so a critical question blocks a release.
  - `forbidden_claim_rate` is reported only when a question lists claims.
  - Both keys are checked on load; `check_golden` flags a forbidden claim in the expected
    answer or the gold evidence.
- **`rag-titan golden suggest FILE`**: the judge's model suggests variants and claims (at most 3
  each, checked by code). They wait in `suggested` until **`rag-titan golden review`** accepts
  all, some or none of them.
- **Who approved, and when**: every review and batch decision keeps `at` (the date) and `by`
  (`--by NAME` or `RAG_TITAN_REVIEWER`; never taken from git or the system).
- **`rag-titan golden sizes FILE --files`**: `evidence_size` is `short` (one sentence of at most
  25 words), `long` or `crossing` (a blank line or a heading inside the span). It is a report
  slice, and the chunking readiness asks for long or crossing evidence when all of it is short.
  `golden generate` and `from-questions` label new records.
- **`rag-titan evaluate --blocks`**: `detect_blocks()` finds tables, whole lists, code and quotes
  in the documents, and `structural_integrity` says how many a chunk cuts. Opt-in.
- **`rag-titan golden distractors FILE --files`**: up to 3 look-alike passages per question that
  the model confirms do not answer it, kept as `related_evidence`. Retrieval and reranking then
  score `gold_above_distractors`, only for questions that have them.
- **`rag-titan golden from-report FILE --report REPORT --files`**: for each failed question, one
  style rewrite and one near miss (a question the documents do not answer), checked like
  `golden generate` drafts and written to `FILE.from-report.json` for review. A rewrite keeps
  the person's evidence; a draft worded like a golden question or an earlier draft is dropped.
- Docs: [Richer answer keys](https://aion7891.github.io/rag-titan/golden-answer-keys/) with an
  animated diagram and a replayed terminal demo, recipe 8 section 10, the command line page and
  the metrics page.

### Fixed
- `--files docs/` (`rag-titan evaluate`, `index`, `ask`) reads a plain folder file by file
  again. Since 0.15.3 every folder was read as an OKF bundle, so a folder of `.md` files gave
  "No chunks created". A folder is an OKF bundle only when it has OKF content (`okf_version` in
  its `index.md`, or a concept page with a `type`); a `.zip` file still always is.

## [0.16.7] - 2026-12-31

Is your golden set good enough to trust a score made with it? `rag-titan golden score` says it
by code, with no model, and says what to add. Two more commands make a set ready for a
release: critical questions a release must pass (`evaluate --fail-on-critical`), and a split
that keeps a test part aside. Nothing new to install.

### Added
- **`rag-titan golden score FILE`** (`golden_score()` in `rag_titan.evaluation.golden_score`):
  five parts, each from 0 to 100, and their weighted mean.
  - **C** capabilities: the share of the 8 question types with at least 2 questions.
  - **S** scenarios: the share of the report's slices (each `task_type`, `difficulty`, `topic`
    value) with at least 5 questions; how many reach 30, the size a report ranks, is said too.
  - **V** trusted: the share the judge passed or a person validated.
  - **E** evidence: the share with complete answer keys; with `--files`, every quote must still
    be in the documents.
  - **R** risks: the share of the brief's Risks a question covers (it holds every meaningful
    word of the risk). n/a without a brief: an n/a part is left out and named.
  - `--weights V=2,R=2`, `--json`; a `ready` / `thin` / `missing` row for each stage (chunking,
    retrieval, answer, citations, unanswerable, multi_hop); warnings for near-duplicate
    questions and a low type balance; what would raise the score most.
  - `rag-titan golden --size N` and `golden judge` end with the score in one line.
- **Critical questions**: `"critical": true` on a golden record. `rag-titan golden critical
  FILE` lists them, marks them (`--ids`, or `--from-risks --brief`: the questions that cover the
  brief's Risks) or takes the mark away (`--unmark`). Marking keeps the judge's verdict.
  - Every evaluation prints how they did and keeps it as `analysis["critical"]`.
  - **`rag-titan evaluate --fail-on-critical`** exits with 1 when a critical question failed,
    has no known result or was not asked (`--golden`, `--auto`, `--input`, `--runs`).
  - With `--auto`, a critical question checked less than the level stops the run instead of
    being left out.
- **`rag-titan golden split FILE`** (`split_golden()`): writes `FILE.tune.json` and
  `FILE.test.json` (`--test`, default 0.3, `--seed`, `--force`). Each question type in the same
  share; questions that share evidence, a quote, or a rewrite stay on one side; critical
  questions in both; the same file and seed give the same split.
- Docs: [Score your golden set](https://aion7891.github.io/rag-titan/golden-score/) with an
  animated diagram and a replayed terminal demo, recipe 8 section 9, the command line page.

### Changed
- The golden demos of recipe 8 end with the new score line.

## [0.16.6] - 2026-12-30

From your documents to a scored RAG in one command: `rag-titan evaluate --files docs/ --auto
--judge` uses your golden set (or writes it), has two models judge it, warns when the documents
changed since, and scores your RAG on the questions checked enough. Before that, two trust holes
are closed: clear questions are no longer flagged because their answer is only in the documents,
and a multi-hop question whose description fits two things now waits for review. Nothing new
to install.

### Added
- **`rag-titan evaluate --files docs/ --auto`**: `golden.json` (or `--golden`) is used again
  with no model call, or written by the models of your settings (`--size`, default 50,
  `--brief`, `--verifier-model`). An existing golden file is never overwritten:
  `--regenerate` writes `golden-v2.json` (or `-v3`, ...) and uses it.
  - **`--judge`**: the default judges (`gemma4:latest`, `gemma3:4b`) check the set; only new or
    changed records cost calls.
  - **What it trusts**: it scores only the questions checked enough (`judged` with `--judge`,
    `auto` without, or `--require-validated`) and says so in one line, e.g. `8 questions: 0
    checked by a person, 6 passed the judge, 2 to fix, 0 unsure, 8 accepted by the generator;
    scored on 6 (level judged).` (`--golden` alone still stops when a question is below the
    level.)
  - **Did the documents change?** A new golden set keeps a fingerprint of each document in
    `golden.quality.json` (`"documents"`); `--auto` names the documents changed, added or
    removed since. A set written by hand or before 0.16.6 gets a note that it can't tell.
  - Folders work: `--files docs/` is expanded to its files.
- **`rag-titan golden --files docs/ --size N --judge`**: writes the golden set, then judges it,
  with the same role options as `golden judge`. If the judges stop (`--max-calls`), it says to
  go on with `rag-titan golden judge FILE`, so no second set is written.
- **The first-hop check for multi-hop questions** (`verify/first_hop.py`, tag
  `ambiguous_first_hop`): code picks the passages that could fit the question's description (no
  evidence, no shared term, every number of the question), the checker names any other thing
  that fits, and code keeps a name only when its passage has it and it is of the question's
  kind. A reply in words is turned into JSON by a short second call; an unreadable reply means
  review, never accept. B1 (gemma4 writes, qwen3:4b checks): "Where is the router that comes
  with a 30-month warranty assembled?", accepted before, now waits for review naming the other
  router; the right multi-hop question stays accepted.
- Docs: a one-command diagram drawn from a replayed run (`auto-flow.svg`), a replayed terminal
  demo of `golden --judge`, recipe 8 section 8, `cli.md` "From documents to a score in one
  command".

### Changed
- **clear_question is judged from the question alone** (`judge/clarity.py`, prompt
  `clarity-2`): each judge gets the question with no passages, and is told that "you" and "we"
  mean the company. In a dispute the adjudicator sees both judges' reasons. B3 (gemma4:latest +
  gemma3:4b): right records passed 74 of 75 (was 70), planted errors caught 71 of 72 (was 69),
  unclear questions 9 of 9 (was 7). Recipe 8's demo now passes "When must you submit a leave
  request?" (pass 6 · fix 2, was 5 · 3).
- Prompt versions: `judge-3`, `adjudicate-5`, `clarity-2`; the verifier gets `fh-2` and
  `fh-json-1`. Verdicts of 0.16.5 are judged again on the next run (the prompt versions are in
  each verdict's key); generation replies already cached stay valid.

## [0.16.5] - 2026-12-30

Check your golden set before you trust it: `rag-titan golden judge` checks every golden record,
never your RAG's answers. Code checks first, then two local models judge each record blind to
each other, and an adjudicator settles only what they disagree on. A brief says what the set
should test, for the question writer and for the judge. Nothing new to install: the default
judges are local Ollama models (`gemma4:latest` and `gemma3:4b`).

### Added
- **The golden judge** (`judge_golden()`, `rag-titan golden judge FILE --files docs/`): 8
  checks per record (correctness, faithfulness, completeness, evidence_fit, single_answer,
  answerable, clear_question, fits_brief).
  - **Code first, with no model** (`judge/rules.py`): a number that is not in the evidence, a
    quote that is not in the documents, evidence that holds none of the required facts, and
    evidence under the brief's Skip all fail at once.
  - **Two blind judges.** The judge and the reviewer get the same message. A judge only labels
    (each claim, each required fact, a few yes/no questions) and quotes the words that prove
    each label; code checks every quote word for word and computes the scores.
  - **The adjudicator** decides only the disputed checks, with proof. For answerable it says
    yes or no (`found_in_passages`) and code turns that into pass or fail.
  - Each record ends `pass`, `fix` or `unsure` (a person decides), with reasons, in its
    `"validation"`, and `golden.judge.json` keeps every verdict.
- **Any model in any role:** `--judge-*`, `--reviewer-*` and `--adjudicator-*` (`-provider`,
  `-model`); a cloud role reads only its own key variable and a notice says what is sent where.
  Local models run with temperature 0 and a fixed seed, from the CLI and from Python. A model's
  digest is kept in each verdict, and a warning names a judge that also wrote the records.
- **Reruns cost nothing:** a record is judged again only when its verdict key changes (the
  record, its passages, the brief, the prompts, the models). `--only fix,unsure` judges some
  again, `--max-calls` and `--workers` as for generation, and `--check` checks with no model
  that every verdict is up to date (exit 1 if not), for CI.
- **`require_validated="judged"`** (`--require-validated judged`): also the records the judge
  passed, as long as they are unchanged since.
- **`golden review`** shows unsure and fix records first, with the judge's reasons; confirming
  a fix record asks once more; editing a record drops its verdict.
- **The brief** (`rag-titan golden brief`, `brief=` and `--brief` for generation and the
  judge): Purpose, Who asks, How they ask, Answers should and Risks guide the writer's prompt;
  Focus (60% of the single-passage questions) and Skip (no question) are applied by code; Out
  of scope topics become unanswerable questions people really ask. Only what you change from
  the default is used, so the default brief changes nothing.
- **Benchmark B3** (`tools/benchmarks/b3_*.py`, in the repository): 75 right records from B1
  and 72 copies with one planted error each. Local run (gemma4:latest judge and adjudicator,
  gemma3:4b reviewer): 69 of 72 planted errors caught (95.8%), 70 of 75 right records passed
  (93.3%), none sent to a person. Its weak spot: small judges sometimes call a question
  unclear because its answer is only in the documents.
- Docs: [Judge your golden set](https://aion7891.github.io/rag-titan/golden-judge/) and
  [Write a brief](https://aion7891.github.io/rag-titan/golden-brief/), with replayed terminal
  demos of real runs and a diagram drawn from the real brief code; recipe 8 gains a judge
  step, recipe 6 a judge tip, `cli.md` the new commands.
- `OllamaLLM(options=...)`: Ollama options sent with every request.

## [0.16.4] - 2026-12-29

Golden sets with every kind of question: the generator now writes comparison, multi-hop and
summary questions from passages that name the same thing, rewrites accepted questions in other
words, as keywords and with a typo, and tops up the types it is short of. Questions on several
passages get their own checks, so a copy of the evidence that says something else still sends a
question to review. Nothing new to install.

### Added
- **Comparison, multi-hop and summary questions.** A passage graph (`generate/graph.py`, code
  only) links passages that share a rare name, code or number with a unit; pairs seed comparison
  and multi-hop questions, groups of 3 to 5 a summary. The writing model sees labelled facts of
  each passage (the right ones first: bridge facts for multi-hop, the most alike pair for a
  comparison), returns the labels it used, and may reply `{"skip": true}`. Code checks that every
  passage gives part of the answer, that a multi-hop question does not write the shared term and
  takes its answer from the last hop, and that no label ("passage A2") leaks. With too few links,
  the summary says which questions were written as one-passage ones.
- **Check 5 by type** (`verify/by_type.py`): a numeric answer's numbers are in the quotes, every
  passage of a comparison or summary gives a required fact, and a multi-hop question one passage
  answers alone becomes a one-passage question waiting for review. Records get `hops`, and
  multi-hop ones `evidence_order` (first hop first).
- **Check 4 for evidence in several passages.** A code copy check (`verify/copies.py`, no model
  call): a sentence elsewhere that names the same subject and shares half its words or more is
  an alternative when it only leaves words out or adds some, a conflict when it replaces a word
  or number. A multi-hop question also gets its other second hops (`verify/hops.py`): another
  passage with the shared term that gives another answer sends it to review, tagged
  `several_answers`.
- **Style rewrites** (`styles=`, `--styles`): accepted questions rewritten with the same answer,
  evidence and required facts: `paraphrase` (the writing model, checked by a round trip and a
  higher lexical gap), `keyword` (code: names and codes first) and `noisy` (code: lowercase,
  one typo). Default 70 / 15 / 10 / 5; rewrites get `style`, `provenance.variant_of` and
  `provenance.rewrite`, and the analysis slices by `style` compare like with like.
- **Rebalancing:** up to 2 top-up rounds for short types, easy questions above the 30% share
  reworded to be harder (`provenance.hardened_from`), and the difficulty against the 30 / 40 / 30
  target in the summary.
- **`--mix` and `--styles`** on `rag-titan golden --size` (`fact=3,multi_hop=2`, `none`).
- `golden.quality.json`: `planned`, `styles`, `short_styles`, `moved`, `top_ups`, `hardened`,
  `difficulty_target`, `short_difficulty`.
- **Benchmark B1 with people pages** (`tools/benchmarks/`, in the repository): 40 designer pages
  as planted multi-hop bridges, and scores for multi-hop validity, comparisons and rewrites.
  With gemma4 writing and qwen3:4b checking (150 questions, 190 documents): answer and evidence
  precision 114/114, comparisons 10/10, rewrites 45/45, conflict recall 20/22, 2 conflicts
  accepted (one-passage questions). Multi-hop: 1 accepted, and it was wrong (its first hop fits
  several routers); 6 of the 7 waiting for review are built on a changed copy. gemma3:4b wrote no
  linked question that passed.
- Docs: the [golden generation reference](https://aion7891.github.io/rag-titan/golden-generation/)
  (the plan, questions on several passages, check 4 and 5 for them, styles, rebalancing, B1 for
  0.16.4); the recipe [Generate a golden set](https://aion7891.github.io/rag-titan/cookbook/generate-golden/)
  rerun for real with 0.16.4; robustness by style in the
  [analysis reference](https://aion7891.github.io/rag-titan/analysis-reference/).

### Changed
- **The default mix has 8 types** (fact 30, procedural 15, multi-hop 15, numeric 10,
  comparison 10, unanswerable 10, conditional 5, summary 5), and **rewrites count inside
  `size`**: `size=50` now writes about 35 questions and 15 rewrites of them. Pass
  `styles=None` (`--styles none`) for written questions only, and `mix=` (`--mix`) for the old
  types.
- A question dropped for low confidence now says why ("low confidence: 0.57 (alternatives 0.95,
  type 0.6)").
- Prompts `linked-3` and `paraphrase-1` are new; records list them in `provenance.prompts`.

### Fixed
- The quality report no longer stops a finished run when a candidate has no drop reason.

## [0.16.3] - 2026-12-28

Golden labels you can trust, and cheaply: the generator now finds other passages that answer a
question too (and flags documents that contradict each other), a RAG that retrieves such a
passage is scored as right, and a person can review every question or audit a sample in the
terminal. `require_validated` chooses how checked the questions must be. A second benchmark
(B2, SQuAD 2.0) measures the checker on labels people wrote. Nothing new to install.

### Added
- **Other passages that answer (check 4).** Each generated question's 10 best-matching other
  passages are judged by the checking model in one call. One that gives the same answer
  becomes `alternative_evidence` (with a quote found by code); one only on the topic,
  `related_evidence`; one that gives a **different** answer, `conflicting_evidence` with the
  model's answer and a `note`: the question waits for review, whatever its confidence. An
  agreeing alternative sets the factor 0.95, a conflict 0.4. `load_golden()` and
  `check_golden()` check these spans like `expected_evidence`.
- **Alternatives in scoring.** Recall, hit rate, MRR and average precision count the gold
  chunks and each alternative as ways to answer: retrieving either is right. nDCG grades gold
  3, alternative 2, related 1. A golden set without these fields scores exactly as before.
- **`rag-titan golden review FILE`** and **`review_golden(path)`**: one question per screen,
  `c` correct, `w` wrong (moved to `FILE.rejected.jsonl` with your reason), `e` edit the answer
  and required facts, `s` skip, `q` quit. Every answer is saved at once (never a half-written
  file), and `FILE.original.json` keeps the first version.
- **`rag-titan golden audit FILE --size 100`** and **`audit_golden(path, size=100)`**: a random
  sample in each question type, marked right or wrong; the 95% Wilson upper bound of the error
  rate decides. At 10% or less, every question the generator accepted gets
  `{"method": "batch", "error_upper": ...}`.
- **`require_validated` levels** for `evaluate_any()` and `build_dataset()`, and
  **`--require-validated yes|batch|auto`** on `rag-titan evaluate --golden`: `True` (a person
  checked each), `"batch"` (or an accepted audit batch), `"auto"` (or accepted by the
  generator's checks, confidence 0.9 or more). The refusal names up to 10 questions and why.
  Defaults unchanged.
- **Cloud checkers: `--verifier-provider`** (and `rag_titan.verifier_llm.build_verifier_llm()`):
  a checking model from another provider reads only its own key variable (`ANTHROPIC_API_KEY`,
  `OPENAI_API_KEY`, ...) and default address, never `LLM_API_KEY` or `LLM_BASE_URL`. A missing
  key stops before the first call.
- **A clean stop when a model goes away.** A failed call (server down, network, key refused)
  raises `ModelUnavailable` (`rag_titan.evaluation.runtime`); the run writes what is done,
  `stopped` in the quality file says why, and the same command resumes from the cache.
- **Benchmark B1 with catalogs** and **benchmark B2** (`tools/benchmarks/`, in the repository).
  B1 (gemma3:4b writing, qwen3:4b checking, 150 questions, 30 catalog pages that copy or
  change 240 facts): answer precision 116/116, evidence 116/116, unanswerable 21/21,
  alternative recall 24/25, conflict recall 19/20, 1 conflict accepted. B2 (SQuAD 2.0 dev, 100
  human labels and 200 corrupted copies, downloaded on demand): 200/200 corrupted rejected,
  68/100 human accepted and 18 more waiting for review, every record at confidence 0.9 or more
  right.
- Docs: review and audit in the recipe [Generate a golden set](https://aion7891.github.io/rag-titan/cookbook/generate-golden/),
  rerun for real with 0.16.3; the [golden generation reference](https://aion7891.github.io/rag-titan/golden-generation/)
  with check 4, the fact rules, review and audit, cloud models, B1 and B2; alternatives in
  [Evaluating every stage](https://aion7891.github.io/rag-titan/stage-evaluation/); the trust
  levels in [Evaluate your own RAG](https://aion7891.github.io/rag-titan/cookbook/any-rag/).

### Changed
- **The required facts decide the round trip.** An answer agrees when it holds every required
  fact that adds to the question; token F1 0.5 decides only for a record with none. In B2 the
  F1 floor alone dropped 72 of 100 right human labels and caught no corrupted one.
- **A required fact must add to the question.** Facts that only repeat the question's words
  ("Pemba C3 drone" for "Where are Pemba C3 drones built?") are left out of new records; a
  written question with no other fact fails the code checks and is rewritten.
- `ask_json()` and `parse_json_reply(text, shape)` take the first JSON value of the shape asked
  for, so a "[1]" in the words before an object is no longer read as the reply.
- A reply in words to check 4 is turned into JSON by a short second call (prompt
  `alt-json-1`); a question whose check 4 still cannot be read waits for review
  (`alternatives_unchecked`).

### Fixed
- **`required_fact_coverage` matches whole words:** "7 hours" is no longer found in "37 hours".
  Answer scores with a required fact inside a longer number or word can change.
- Tests that need `docs/` or `examples/` skip in the PyPI source package instead of failing.

## [0.16.2] - 2026-12-27

Golden questions from your documents, checked by a second model: `rag-titan golden --files
docs/ --size 50` writes a golden set in minutes, and `--verify` finds and checks the evidence of
questions you already have. Every label is traced to its evidence, checked by code and by a
different model, and marked as not yet reviewed by a person. Nothing new to install.

### Added
- **`generate_golden(files=... or documents=..., size=50, llm=..., verifier=...)`**
  (`rag_titan.evaluation`) and **`rag-titan golden --files docs/ --size 50 --verifier-model
  qwen3:4b`**. Evidence first: the writing model lists facts with quotes from a passage, code
  finds every quote in the document, then a question is written from those facts only.
  - **Code checks** on every question: a real question of 5 to 40 words, no "according to the
    passage", not starting with "it" or "this policy", the required facts copied from the
    answer, the answer made of the evidence's words, not a copy of the quote. A failure gets
    one retry that names the problem.
  - **Verification by the second model:** a round trip (it answers from the evidence alone and
    must give every required fact) and a closed book (a question it answers right without any
    document tests memory, not your documents, and is dropped; `keep_parametric` keeps it).
  - **Unanswerable questions** as near misses: an accepted question gets one detail changed
    ("laptop" -> "tablet"), kept only if none of the 20 best-matching passages answers it and
    the verifier cannot answer it without documents.
  - **Confidence**, type confirmation (fact, numeric, procedural, conditional, unanswerable)
    and **difficulty** (lexical gap, hops, BM25 look-alikes, reasoning) for every question:
    0.9 and above is accepted, 0.6 to 0.9 waits for review.
  - Writes `golden.json`, `golden.candidates.jsonl` (every candidate and why it was dropped)
    and `golden.quality.json` (yield, types, difficulty, what is short of the plan, model
    calls). Records pass `check_golden()`, keep `"validated": false`, and record the models and
    prompt versions in `provenance`.
  - **Cached and resumable:** every reply is stored in `.rag_titan_eval/cache.sqlite`, so a
    rerun costs no model calls and a stopped run resumes. `max_calls` stops cleanly at a limit
    and still writes a valid set; `workers` asks several questions at once; an existing golden
    file is never overwritten (`golden-v2.json`).
- **`golden_from_questions(questions, files=..., llm=..., verifier=...)`** and **`rag-titan
  golden --questions questions.txt --files docs/ --verify`**: your questions keep their wording;
  the evidence is found (BM25, then the model quotes it), checked by code and by the round trip.
  A question is never dropped: one that fails a check is kept for review with a `"note"` that
  says what to look at.
- **The model runtime** (`rag_titan.evaluation.runtime`): `CachedLLM` (SQLite reply cache, call
  limit, thread-safe) and `ask_json()` (JSON replies checked, one explained retry).
- **Benchmark B1** (`tools/benchmarks/`, in the repository): 120 made-up product sheets rendered
  from 960 known facts. With gemma3:4b writing and qwen3:4b checking, 150 questions asked:
  answer precision 125/125, evidence precision 125/125, unanswerable validity 21/21, yield 60%.
- Docs: a new recipe, [Generate a golden set](https://aion7891.github.io/rag-titan/cookbook/generate-golden/),
  recorded from a real run, and the
  [golden generation reference](https://aion7891.github.io/rag-titan/golden-generation/) with
  every check, threshold and the B1 results and their limits.

### Changed
- `rag-titan golden`: `--questions` is optional when `--size` is given. Without `--size` or
  `--verify` it writes the same template as before.

## [0.16.1] - 2026-12-01

Evaluate any RAG with one call: rag-titan asks your system the golden questions, finds what
it returned in your documents, and gives the same report and analysis as for its own
pipelines. No chunk ids, no data file to build, and nothing new to install.

### Added
- **`evaluate_any(rag, golden, files=... or documents=...)`** (`rag_titan.evaluation`): `rag` is
  a function that answers one question, a `RagAdapter`, or a rag-titan pipeline. A function
  returns the answer text, or a dict with `answer` and what it found: `retrieved`, `reranked`,
  `context` (passages as `{"text", "doc_id"}`, `{"id", "text"}` or plain text), `abstained`,
  `citations`, latencies, `cost_usd`, `total_tokens`. Every stage it returns is scored; the
  others are skipped and listed as not checked. A misspelt key is an error that lists the
  right names.
  - Returned text is **found in your documents** (spacing may differ), so systems without
    stable chunk ids are scored exactly: on the offline test pipeline, texts only give the
    same failure codes, task success and recall as the pipeline's own chunk ids.
  - **Stand-in gold chunks** for evidence no returned passage holds, so a missed question
    counts as recall 0 instead of "not measured".
  - **Chunking** is scored when the adapter's `chunks(doc_ids)` gives the system's chunks of
    the gold documents (asked once, for those only); otherwise it is skipped, never guessed.
  - `documents=` may be a function `doc_id -> text`, called only for the documents that
    matter, for collections too big to load. `workers=` asks several questions at once.
    A question where the system raises is recorded in `report["errors"]`; the run goes on.
  - A rag-titan pipeline gives exactly the report of `evaluate_stages()`, with the analysis.
- **`FunctionRag(function, chunks=None)`** and **`RagAdapter`** (`rag_titan.evaluation`).
- **Logs:** `runs_from_jsonl(path, rename=...)` and `evaluate_logs()`
  (`rag_titan.evaluation.adapters`), and **`rag-titan evaluate --runs logs.jsonl --golden
  golden.json --files docs/ --rename query=question response=answer`**. Runs are matched to
  golden questions by id or question text; a log keeps only the timings it recorded.
- **Compare two setups:** `compare_reports(a, b, names=[...])` (`rag_titan.evaluation.analysis`)
  and **`rag-titan compare a.json b.json --names A B`**. Each metric is compared question by
  question; the verdict names the better setup only beyond noise, task success also gets
  McNemar's test, latency and cost show their direction.
- The analysis lists every question as passed, failed or unknown (`outcomes`).
- Docs: [Evaluate your own RAG](https://aion7891.github.io/rag-titan/cookbook/any-rag/)
  rewritten around `evaluate_any`, with a runnable starter-kit folder (`any-rag/`) and its
  real output; the [analysis reference](https://aion7891.github.io/rag-titan/analysis-reference/)
  has the exact rules; the command line page covers `--runs` and `compare`.

### Changed
- `build_dataset()`'s joining of runs with golden questions is the public `join_runs()`, and
  its review check `check_reviewed()`; `build_dataset()` behaves exactly as before.

## [0.16.0] - 2026-12-01

Evaluation you can act on: every number gets an error range, every failed question
gets a cause, and the report says which kind of question fails and where. No model
is called and nothing new is installed. Existing reports, golden files and scripts
behave exactly as before (a snapshot test of every shipped report, and of its
Markdown, checks it).

### Added
- **The analysis** (`rag_titan.evaluation.analysis`; `analyze(report, data, golden)`,
  also in `rag_titan.evaluation`), stored in `report["analysis"]`:
  - a **failure code for every failed question**, from the first stage that lost its
    evidence: `CHUNKING_SPLIT`, `EMBEDDING_MISS` (an exact vector search over your
    vectors also misses it), `RETRIEVAL_MISS`, `RETRIEVAL_PARTIAL`, `RERANK_DROP`,
    `CONTEXT_DROP`, `OVER_REFUSAL`, `HALLUCINATION`, `INCOMPLETE`, `WRONG_ANSWER` and
    `FALSE_ANSWER`. A stage the pipeline gave no data for is skipped and listed, never
    guessed;
  - the **funnel**: how many answerable questions each stage kept, and the success you
    would get if that stage were perfect;
  - **slices** by golden metadata (`task_type`, `difficulty`, `topic`, `style`, `hops`,
    and whether the documents can answer the question), each with a Wilson range;
  - the **weakness map**: the (slice, failure code) cells that fail clearly more than
    the rest (z above 2.6, at least 5 failures, at least 30 questions in the slice and
    in the rest), largest excess first, with what to try. A broad cell whose failures
    are mostly those of a more concentrated one is folded into it;
  - **error ranges**: Wilson for pass rates, a bootstrap for every per-question
    metric, and a range for the overall score and for each stage score (the same
    questions drawn again through the scorecard, about 0.1 s);
  - `paired_bootstrap()` and `mcnemar()` to compare two runs on the same questions
    (exact p-value up to 1000 disagreements);
  - a short text `summary`, plain ASCII, wrapped at 88 columns.
- **`rag-titan evaluate --golden golden.json`.** With `--files`: indexes your
  documents, asks every golden question, scores every stage (embeddings too) and
  analyses the result; several `--rag-type`, `--chunker`, `--retriever` or `--reranker`
  values give a report each and a comparison table. With `--input`: adds the analysis
  to your own logged data, the golden file giving the question metadata.
  `evaluate_file(..., golden=)` does the same in Python.
- **Markdown report sections** when a report has an analysis: summary, confidence,
  where answers are lost, a table per slice, weakest areas, failed questions grouped
  by cause (with what was asked, expected and answered) and caveats. A report without
  an analysis is written exactly as before.
- **Optional golden metadata** (`task_type`, `difficulty`, `difficulty_score`, `topic`,
  `hops`, `style`, `weight`, `smoke`, `validation`), checked when the file is loaded.
  Evidence given as a span may keep its `quote`; `check_golden()` compares it with the
  document text at those offsets and says when the document changed.
- `ReportManager().compare_with_baseline()` and `regressions_beyond_noise()` (in
  `rag_titan.evaluation.reports`).
- Docs: recipe 7, [Find where it fails](https://aion7891.github.io/rag-titan/cookbook/weakness-map/),
  with a runnable starter-kit folder (`weakness-map/`, a stand-in RAG with a planted
  fault) and its real output; the
  [analysis reference](https://aion7891.github.io/rag-titan/analysis-reference/) (every
  rule, formula and limit); a section on telling a real change from noise in
  [Catch regressions](https://aion7891.github.io/rag-titan/cookbook/regressions/); the
  optional labels in [Build a golden set](https://aion7891.github.io/rag-titan/cookbook/golden-set/).

### Changed
- **Regressions beyond noise.** With `--baseline` (and `evaluate_file(baseline=)`), when
  both reports keep the per-question values behind a metric and share at least 20
  questions, a metric counts as a regression only if it is worse by more than the
  tolerance **and** a paired bootstrap on the shared questions puts the whole change on
  the worse side. Changes beyond the tolerance but within the noise are listed apart
  (`within_noise`) and do not fail `--fail-on-regression`. Anything else (latency,
  chunking and embedding numbers, fewer than 20 shared questions) uses the fixed
  tolerance as before. `find_regressions()` and `ReportManager().regressions()` are
  unchanged.
- `load_golden()` now refuses a metadata key with a wrong value (for example
  `"difficulty": "Hard"` or `"weight": 0`), naming the question. Files without these
  keys load as before.

### Fixed
- The scorecard no longer crashes with `ZeroDivisionError` when a reranker pushes every
  relevant chunk out of the list (`ndcg_gain` of -1): the whole evaluation failed for
  exactly the pipeline that most needed a report.

## [0.15.3] - 2026-11-27

Open Knowledge Format (OKF) bundles: check them, and index them so answers come
from current knowledge and show how far each passage can be trusted.

### Added
- **Read OKF bundles** (`rag_titan.okf`, OKF v0.3; v0.2 and unversioned bundles
  are read with the spec's fallback): a folder of Markdown files with YAML
  frontmatter, or a `.zip` of one. Concepts, skipped files, assets, reserved
  files (`index.md`, `log.md`) and the bundle metadata (`okf_version`, `title`,
  `description`, `license`) are sorted as the spec says. Reading is safe: dot
  paths are skipped, a symbolic link or zip entry that leads out of the bundle is
  never read, and YAML follows the 1.2 rule for booleans (`on`, `yes`, `no` stay
  text) and refuses duplicate keys.
- **Trust, freshness and lifecycle:** trust tiers (unverified, machine-confirmed,
  human-reviewed) from current verification events only, so a tier drops when the
  content changed after a review; staleness from `stale_after` (a value that cannot
  be read is never fresh); status, and `superseded_by` followed to the concept that
  replaced an old one. Links and path fields resolve from the bundle root or the
  file's folder, never outside the bundle.
- **`rag-titan okf validate`** (errors and warnings; exit 1 on errors, `--strict`
  for warnings too, `--json`) and **`rag-titan okf info`** (concepts by type,
  trust tier, status; stale; broken links). In Python: `validate_bundle()`.
- **Index a bundle:** give its folder or `.zip` to `index()` or `--files`. Each
  concept becomes a document, and every chunk keeps the concept's facts in
  `chunk["metadata"]` (also in a saved index). `OKF_INCLUDE=current` (default)
  leaves out deprecated concepts; `all` keeps every one. `OKF_MIN_TRUST` leaves out
  concepts below a trust tier. CLI: `--okf-include`, `--okf-min-trust`. The model
  sees each OKF passage's trust tier, status and staleness in its source line.
- `pip install "rag-titan[okf]"` (PyYAML).
- `examples/okf_rag.py` with an example bundle (`examples/okf_bundle/`) where three
  policies changed and the old versions stay deprecated. Guide:
  [OKF knowledge bundles](https://aion7891.github.io/rag-titan/okf/). With
  `gemma3:4b`, three runs: with `OKF_INCLUDE=current` 12 of 12 answers gave the
  current value; with `all` the old version was always among the passages read,
  and 5 of 12 answers also gave the old value.

### Changed
- A document's `metadata` is copied onto each of its chunks (every chunker,
  parent-child too). Documents without metadata give exactly the same chunks.
- A folder or `.zip` in the files to index is read as an OKF bundle.

## [0.15.2] - 2026-11-25

More model providers through one built-in client. Ollama and Claude work as before.

### Added
- **OpenAI-compatible providers** for answers, agents and embeddings, with no SDK
  and nothing extra to install: `LLM_PROVIDER` / `EMBED_PROVIDER` accept `openai`,
  `gemini`, `openrouter`, `huggingface` (`hf`, chat only), `lmstudio`, `vllm`, and
  `openai_compatible` for any other server (`LLM_BASE_URL`, `EMBED_BASE_URL`).
  Keys come from `OPENAI_API_KEY`, `GEMINI_API_KEY`, `OPENROUTER_API_KEY`,
  `HF_TOKEN`, or `LLM_API_KEY` / `EMBED_API_KEY`. Default models (when `LLM_MODEL`
  / `EMBED_MODEL` are unset): `gpt-5-mini` and `text-embedding-3-small` (OpenAI),
  `gemini-3.7-flash` and `gemini-embedding-001` (Gemini), `openai/gpt-5-mini` and
  `openai/text-embedding-3-small` (OpenRouter), `openai/gpt-oss-120b` (Hugging
  Face). [Setup](https://aion7891.github.io/rag-titan/configuration/#openai-gemini-openrouter-hugging-face-and-local-servers).
- `OpenAICompatibleLLM` (`rag_titan.llm`): Chat Completions with tool calls, so
  agents work; clear errors for a missing key (naming the variable), a reply
  without an answer, and a reply cut off at the length limit.
- `OpenAICompatibleEmbedder` (`rag_titan.embeddings`): batches, vectors put in
  order by their index, and a check that every vector has the same size.
- `rag_titan.providers`: the providers, their addresses, key variables and
  default models in one place.
- Checked against a real server: pointed at Ollama's own OpenAI-compatible
  endpoint, chat, agent tool calls and RAG answers work, and search found the same
  top-3 chunks for every help-desk question as the native Ollama client (recall@3
  1.000, MRR 0.917 for both).

### Changed
- **API keys never enter the settings.** They are read from the environment only
  when a client is made, so they cannot appear in reports, traces or logs.
- `EMBED_MODEL` now defaults to the embedding provider's own model
  (`nomic-embed-text` for Ollama, as before). In `.env.example` it is commented
  out, so switching `EMBED_PROVIDER` alone is enough.
- An unknown provider name lists every provider.

## [0.15.1] - 2026-11-23

Two chunkers that need no model. Nothing changes for the existing chunkers.

### Added
- **Markdown chunker** (`CHUNKER=markdown`, `MarkdownChunker`): element-aware
  chunking (chunking handbook 3.5 and 3.7). It reads Markdown as blocks
  (paragraphs, lists, tables, code blocks, quotes such as `> **Warning**`) and packs
  whole blocks per heading section, with the heading path in front. A code block
  with blank lines, a table row or a list item is never cut, and a lead-in line
  ("You get:") stays with the list, table or code after it. A block too big for a
  chunk is cut at its own lines; a big table gets chunks of its own that each
  start with the lead-in and the header row (the offsets point at the rows).
- **TextTiling chunker** (`CHUNKER=texttiling`, `TextTilingChunker`): cuts text
  without headings where the topic changes, from the words alone (Hearst 1997;
  handbook 5.1). The words of `TEXTTILING_WINDOW` sentences (default 3) on each
  side of every gap are compared (cosine, BM25's stopwords left out); it cuts at
  the deepest valleys (Hearst's cutoff, mean − std / 2), moves a cut onto a
  nearby paragraph break, and packs each topic on its own, so overlap never
  crosses a topic change. `tiling()` shows the score and depth of every gap.
  Simplified from the paper: whole sentences, no smoothing (measured: smoothing
  moved most cuts by one sentence), cuts only at valleys.
- `TEXTTILING_WINDOW` setting and `--texttiling-window` (`ask`, `chat`, `index`,
  `evaluate`); `evaluate --chunker` accepts `markdown` and `texttiling`.
- Chunk playground: `markdown` and `texttiling` modes, two example texts, a window
  slider and the topics found; added text (heading path, repeated table header)
  is shown in grey.
- `examples/compare_chunkers.py` with a Markdown handbook and meeting notes
  (`examples/structured_docs/`), gold blocks and topics, and eight questions.
  Guide with the real run:
  [Chunking methods](https://aion7891.github.io/rag-titan/chunking/#a-real-comparison).
  At 300 characters per chunk, `markdown` kept all 13 blocks whole (10 table rows,
  the list, the code and the warning) and repeated the table header in 5 of 5
  table chunks (`recursive` 92% and 1 of 4, `paragraph` and `heading` 69% and
  1 of 3); with
  `nomic-embed-text` it found the whole answer for 8 of 8 questions in the top 2
  chunks, like `recursive` (7 of 8 for `paragraph`, `heading` and `texttiling`,
  which cut a table row in half). On the meeting notes TextTiling scored a
  boundary F1 of 1.00 with window 4 but 0.29 with the default 3 (`paragraph`
  0.00): on short texts, try a few windows.
- A test runs every chunk playground chunker and its Python twin on 407
  generated texts and requires the same chunks (needs Node; skipped without it).

### Changed
- `HeadingChunker` has a `section_packer()` hook (what packs one section's text);
  its chunks are unchanged.

## [0.15.0] - 2026-11-23

The first of the 0.15.x series. Every new setting is off by default: with the
defaults, every search, answer and recorded playground run is the same as in 0.14.0.

### Added
- **Weighted RRF.** Trust one search more when result lists are fused: a list's
  votes count `weight / (k + rank)`. `HYBRID_DENSE_WEIGHT` and `HYBRID_BM25_WEIGHT`
  (default 1.0) for hybrid search; `QUESTION_WEIGHT` (default 1.0) for the
  question's own search in HyDE and RAG-Fusion. In Python:
  `HybridRetriever(..., dense_weight=, bm25_weight=)`,
  `HyDERAG(..., question_weight=)`, `RAGFusionRAG(..., question_weight=)`, and
  `rrf_fuse` / `fuse_ranked(..., weights=)`, `search_and_fuse(..., weights=)`.
- **Keep each search's #1** (`RRF_KEEP_TOP`, default off): the best chunk of every
  fused search always stays in the top results, for hybrid search, HyDE and
  RAG-Fusion. A chunk kept this way says so in its `score_trace`
  (`"kept_as_top_of": ["query_2"]`).
- CLI flags `--hybrid-dense-weight`, `--hybrid-bm25-weight`, `--question-weight`
  and `--rrf-keep-top` / `--no-rrf-keep-top` (`ask`, `chat`, `evaluate`). They
  change only the search, so `evaluate` never re-indexes for them.
- `rag_titan.retrieval.fusion_options`: `check_weight`, `check_weights`,
  `keep_list_tops`.
- Playground: question weight and keep-each-search's-#1 knobs on the HyDE and
  RAG-Fusion pages; vector and keyword search weights on every page while the
  retriever is `hybrid`. The steps show a list's weight and why a chunk was kept
  (`query 1 ×2 #1`, `kept as #1 of query 4`).
- Guides with real numbers:
  [Retrieval](https://aion7891.github.io/rag-titan/retrieval/#trusting-one-search-more-and-keeping-each-searchs-best)
  and [RAG types](https://aion7891.github.io/rag-titan/rag-types/#tuning-the-fusion).
  On the playground's 54 recorded setups per type, keeping each search's #1 with
  `top_k` 2 raised the setups that found all the evidence from 47 to 49 (HyDE) and
  from 50 to 53 (RAG-Fusion) and lowered none; with the default `top_k` 5 those
  counts did not change. `QUESTION_WEIGHT=2` lowered HyDE's count from 47 to 44,
  and on the help desk example `HYBRID_DENSE_WEIGHT=3` lost one error-code
  question (Recall@1 1.000 → 0.833): measure before changing a weight.

### Changed
- **Adaptive RAG** runs its retries under the same `LoopLimit` as Corrective and
  Iterative RAG, so `result["loop"]` says how many searches ran and why they
  stopped (`evidence is good` or `max steps`); its playground page shows the loop.
  The steps and model calls are unchanged: all 540 recorded Adaptive runs replay
  exactly as before.

## [0.14.0] - 2026-11-23

### Added
- **Corrective RAG** (`rag_type="corrective"`): the model grades every retrieved
  chunk from 0 to 10 in one call. *Correct* evidence (a chunk at least
  `CRAG_UPPER`, default 7) is kept; *ambiguous* evidence keeps its good chunks and
  is searched again with a rewritten question; *incorrect* evidence (every chunk
  below `CRAG_LOWER`, default 3) is thrown away and searched again. Only the
  useful sentences of the chunks the model reads are kept, word for word
  (`CRAG_REFINE`, default on), so citations still point to real text. At most
  `CRAG_MAX_RETRIES` searches again (default 1); with nothing good left the answer
  is "I don't know". `CorrectiveRAG(..., fallback_retriever=...)` searches
  somewhere else when the evidence is weak (for example your own web search).
  Inspired by Yan et al. (2024).
- **Iterative RAG** (`rag_type="iterative"`): search, let the model write what is
  still missing and its next search query (or DONE), search again, and answer once
  from everything found. Every search keeps its own best `TOP_N` chunks, so a
  second hop worded unlike the question is not dropped. At most
  `ITERATIVE_MAX_STEPS` rounds (default 3). Inspired by IRCoT (Trivedi et al. 2022).
- **Loop limits** (`rag_titan.rag_types.loops.LoopLimit`): both types cap their
  rounds, stop when a search finds no new chunk, and say why they stopped in
  `result["loop"]` (`max steps`, `no new chunks`, `model said done`,
  `evidence is good`).
- Settings, `.env` and CLI flags: `CRAG_UPPER`, `CRAG_LOWER`, `CRAG_REFINE`,
  `CRAG_MAX_RETRIES`, `ITERATIVE_MAX_STEPS` (`--crag-upper`, `--crag-lower`,
  `--crag-refine`/`--no-crag-refine`, `--crag-max-retries`,
  `--iterative-max-steps`). They change only the search, so `evaluate` never
  re-indexes for them.
- Playground pages for both types with their knobs: the grade of every chunk, the
  sentences kept, each thought and next search, and how the loop ended.
- `examples/corrective_rag.py`, `examples/iterative_rag.py`, and two-hop help desk
  documents (`examples/multihop_docs/`, `examples/multihop_questions.json`). Guide
  with a real comparison:
  [RAG types](https://aion7891.github.io/rag-titan/rag-types/#corrective-rag-corrective).
  On the two-hop questions with keyword search, Iterative RAG got every needed file
  (recall 1.000, Simple RAG 0.700); on the help desk questions with keyword search,
  Corrective RAG lifted recall from 0.500 to 0.833.

### Changed
- Flow diagrams route every arrow that skips a row around a side, so it never
  crosses a box. The diagram code is split into `rag-flow.js` (layout, drawing)
  and `rag-flow-play.js` (lighting up a run); each RAG type's playground knobs live
  in `rag-knobs.js`.
- Playground runs include `"loop"` (`None` for RAG types without a loop).

## [0.13.0] - 2026-11-22

### Added
- **HyDE RAG** (`rag_type="hyde"`): the model writes a short made-up answer, which
  is searched together with the question; the two result lists are fused (RRF) and
  the answer comes from the real chunks only. `HYDE_WITH_QUESTION` (default on;
  off searches with the made-up answer alone, like the paper). Inspired by Gao et
  al. (2022).
- **RAG-Fusion** (`rag_type="rag_fusion"`): the model writes `FUSION_QUERIES`
  rewordings (default 3) in one call; the question and every rewording are
  searched and the lists fused with Reciprocal Rank Fusion. The model's reply is
  read robustly (numbering, bullets, intro lines, duplicates, copies of the
  question), and an unusable reply falls back to the question. Inspired by
  Raudaschl (2023).
- Both work with every retriever and reranker, `TOP_K` and `TOP_N`, and on the
  command line (`--rag-type hyde rag_fusion`, `--no-hyde-with-question`,
  `--fusion-queries`). Guide with a real comparison:
  [RAG types](https://aion7891.github.io/rag-titan/rag-types/#hyde-rag-hyde). On
  the help desk example with keyword search, both found the right files for 0.833
  of the questions, Simple RAG for 0.500.
- `rag_titan.retrieval.fusion`: `rrf_fuse`, `fuse_ranked` and `search_and_fuse`
  (search several queries, fuse with RRF); `QueryTransformRAG`, the shared base
  for RAG types that search with queries made from the question.
- Playground pages for HyDE RAG and RAG-Fusion with their knobs; fused chunks show
  their rank for every query. `examples/hyde_rag.py` and
  `examples/rag_fusion_rag.py`.
- Recording the playground again reuses the replies and vectors already recorded
  (`record_traces.py --fresh` asks the model for everything), so adding a RAG type
  never changes the runs recorded before. `RecordingLLM(..., known=...)`,
  `RecordingEmbedder(..., known=...)`, `record_presets(..., earlier=...)`.

### Changed
- Hybrid search's RRF moved to `rag_titan.retrieval.fusion`; its results are
  exactly the same.
- Flow diagrams draw a step that repeats as a small loop with its step numbers
  ("2–5"), and an arrow that skips a row around the side.

## [0.12.1] - 2026-11-22

### Added
- **One install for every feature**: `pip install "rag-titan[all]"` installs the
  `tokens`, `chroma`, `qdrant` and `rerank` extras together. The README and
  [Getting started](https://aion7891.github.io/rag-titan/getting-started/) list what
  each extra adds, with the CPU-only PyTorch command for `rerank`. A test makes sure
  every new extra is also part of `all`.

## [0.12.0] - 2026-11-22

### Added
- **Parent-Child RAG** (`rag_type="parent_child"`): searches small chunks, then gives
  the model the whole section each one sits in. Sections are used once each and
  added best first within `PARENT_BUDGET` characters. Guide with a real run:
  [RAG types](https://aion7891.github.io/rag-titan/rag-types/#parent-child-rag-parent_child).
  On its example (six steps in one section) Simple RAG listed 1 step and
  Parent-Child RAG all 6, with the same piece size, search and `top_n`.
- `ParentChildChunker` in `rag_titan.chunking`: parents are heading sections (or
  paragraph groups) of at most `PARENT_SIZE` characters, children are cut inside
  them with any chunker; each child keeps its parent's id, text and place.
  `RAGTitan(rag_type="parent_child")` and `rag-titan index --rag-type parent_child`
  index this way; `rag-titan evaluate` gives Parent-Child RAG an index of its own.
- **Two rerankers**: `RERANKER=llm` (the chat model rates every chunk 0-10 in one
  call; chunks are fenced as untrusted data; an unreadable reply keeps the search
  order and says so) and `RERANKER=cross_encoder` (a cross-encoder model,
  `pip install "rag-titan[rerank]"`, `RERANK_MODEL`, scores mapped to 0-1).
  `rag-titan evaluate --reranker ...` compares them.
- **Every RAG knob is a setting**: `TOP_K`, `TOP_N` (empty: each type's own
  defaults), `ADAPTIVE_MAX_ATTEMPTS`, `PARENT_SIZE`, `PARENT_BUDGET`, in `.env`,
  `RAGTitan(settings={...})` and on the command line (`--top-k`, `--top-n`,
  `--max-attempts`, `--parent-size`, `--parent-budget`, and `--reranker` on `ask`
  and `chat`). Guide: [Tuning a RAG type](https://aion7891.github.io/rag-titan/configuration/#tuning-a-rag-type).
- **A playground page per RAG type** (Simple, Adaptive, Parent-Child) with tuning
  knobs, its own diagram, "Things to try" and the same setup as Python code.
  Search, reranking and parents run live for any value; answers replay for the
  recorded settings (the defaults and one knob at a time), and elsewhere the run
  stops at the model step and shows exactly what the model would read. Recorded
  again with `gemma3:4b`: 1,566 runs.
- `examples/simple_rag.py`, `examples/adaptive_rag.py` and
  `examples/parent_child_rag.py`: every knob set and explained, with real output
  on the RAG types page.
- `run(query, trace=None)` on every RAG type, and `Trace.record()` keeps a step
  that failed; `NotRecorded` (a `ValueError`) when a replay has no recording.

### Changed
- `top_n` larger than `top_k`, and sizes that are not whole numbers above 0, now
  raise a clear `ValueError` in every RAG type.
- Adaptive RAG's search sizes come from `top_k` / `top_n` (complex questions 2x,
  +1x per retry); the defaults give the same 4/2, 8/4 and +4/+2 as before.
- `build_rag()` and `RAG_TYPES` live in `rag_titan.rag_types.rag_registry`
  (`from rag_titan.factory import build_rag` still works);
  `build_rag_parts(settings, rag_type=None)`. Evaluation's per-question scoring
  moved to `rag_titan.evaluation.run_scoring` (old imports still work).
- The playground's recording format is now keyed by tuning as well
  (`rag_titan.playground.recording`); the compare page is unchanged.

### Fixed
- `MMRReranker` returned numpy numbers as `rerank_score`; they are plain floats now.

## [0.11.0] - 2026-11-21

### Added
- **Three retrievers, one setting**: `RETRIEVER=dense` (meaning, the default),
  `bm25` (exact words) or `hybrid` (both, fused with Reciprocal Rank Fusion).
  Every RAG type works with all of them. Guide with a real comparison:
  [Retrieval](https://aion7891.github.io/rag-titan/retrieval/). On its help-desk
  example the right file came first for 6 of 6 questions with hybrid, 5 with
  dense and 3 with BM25.
- `BM25Retriever`, `BM25Index`, `tokenize`, `STOPWORDS` and `HybridRetriever` in
  `rag_titan.retrieval`. The keyword index is built from the vector store's chunks
  and rebuilt by itself when the store changes, also for saved stores.
  `BaseStore.all_chunks()` on every store.
- `MMRReranker` (`RERANKER=mmr`): relevant chunks that do not repeat each other.
- `rag-titan evaluate --retriever dense bm25 hybrid` (also with `--retrieval-only`),
  and `--retriever` on `ask` and `chat`. Setups that only differ in retriever or
  reranker share one index.
- `RAGTitan.count()`: how many chunks are indexed.
- RAG playground: a Retriever choice; hybrid search runs as three steps on the
  flow diagram (*Vector search → Keyword search → Fuse ranks (RRF)*), and the fuse
  step shows each chunk's rank in both searches. Recorded again with `gemma3:4b`.
- `rag.flow()` draws any RAG type with its retriever, and `Trace.search()` records
  a retriever's own steps, so new RAG types get this for free.
- `examples/compare_retrievers.py` with `examples/retrieval_docs/`.

### Changed
- Every retriever's `score` is a relevance from 0 to 1, so rerankers work the same
  with all of them. Dense scores (cosine) are unchanged; BM25 is divided by the best
  score for the question and hybrid by the best possible RRF. Raw scores are in
  `score_trace`.
- Flow diagrams name the search step after the retriever ("Vector search" instead
  of "Retrieve"); the step id in traces stays `retrieve`.
- `Playground.info()["flows"]` is keyed by RAG type, then retriever;
  `Playground.run()` / `evaluate()` and `LivePlayground.run()` take a retriever.
- `build_reranker()` and `build_retriever()` live in
  `rag_titan.retrieval.retriever_registry` (`from rag_titan.factory import
  build_reranker` still works); `rag-titan evaluate` moved to `cli_evaluate.py`.

## [0.10.0] - 2026-11-21

### Added
- **Saved vector stores: index once, ask later.** `VECTOR_STORE=sqlite` keeps the
  index in one file (`rag_titan.db`) with nothing to install; `VECTOR_STORE=chroma`
  (`pip install "rag-titan[chroma]"`) and `VECTOR_STORE=qdrant`
  (`pip install "rag-titan[qdrant]"`) keep it in a folder or on a server. Guide:
  [Vector stores](https://aion7891.github.io/rag-titan/vector-stores/).
- `SQLiteStore`, `ChromaStore` and `QdrantStore` in `rag_titan.vector_stores`.
  Every store gives cosine scores and passes the same checks
  (`tests/store_contract.py`, reusable for your own store).
- `rag-titan index --files ...` (`--add` to keep what is indexed); `ask` and `chat`
  use the saved index when `--files` is left out. `--vector-store` and
  `--store-path` on `index`, `ask` and `chat`.
- Adding to an index (`rag.index(files, reset=False)`): a file indexed before is
  replaced instead of stored twice, and chunk ids go on counting, so citations
  stay right.
- The index remembers its embedding model and vector size: searching or adding
  with another embedder stops with a clear message instead of wrong results.
- Settings `VECTOR_STORE_PATH`, `VECTOR_STORE_URL`, `COLLECTION` and
  `QDRANT_API_KEY`.
- `BaseStore.delete_source()`, `get_info()`, `set_info()` and `persistent`, with
  defaults, so stores written for 0.9 keep working.

### Changed
- Evaluation never changes a saved index: `rag-titan evaluate` (also
  `--retrieval-only`), `compare_setups()`, `evaluate_stages()` and
  `collect_dataset()` index into a temporary in-memory copy.
- `vector_store_path` follows the store when it is not set: `rag_titan.db`,
  `rag_titan_chroma` or `rag_titan_qdrant` (`None` for `memory`).
- `build_store()` and `VECTOR_STORES` live in `rag_titan.vector_stores.store_registry`;
  `from rag_titan.factory import build_store` still works.

## [0.9.0] - 2026-11-20

### Added
- **Claude (Anthropic) as the LLM**: `LLM_PROVIDER=claude` (or `anthropic`) and
  your `ANTHROPIC_API_KEY`. Works for RAG answers and for agents (tool calling).
  Plain HTTP with the standard library, so nothing extra to install. Setup:
  [Claude (Anthropic)](https://aion7891.github.io/rag-titan/configuration/#claude-anthropic).
  Thanks to @suvi-tiwary for the first version (#23).
- `AnthropicLLM(model="claude-haiku-5-5", api_key=None, max_tokens=2048,
  temperature=None)` in `rag_titan.llm`. Errors show Anthropic's own reason
  (like "invalid x-api-key") and never the key; a reply cut off at `max_tokens`
  logs a warning.
- Default models per provider: leave `LLM_MODEL` / `AGENT_MODEL` unset and they
  follow `LLM_PROVIDER` (Ollama: `gemma3:4b` / `qwen3:4b`, Claude:
  `claude-haiku-5-5`), so changing the provider alone is enough.
- An unknown `LLM_PROVIDER` now lists the valid choices.

### Changed
- `.env.example` leaves `LLM_MODEL` and `AGENT_MODEL` commented out, so a copied
  file follows the provider's defaults. Setting them works as before.

## [0.8.5] - 2026-11-13

### Added
- Docs: [Evaluate your RAG: the complete guide](https://aion7891.github.io/rag-titan/cookbook/complete-guide/),
  one page from the smallest input file to a report on all seven stages: prepare
  documents, golden questions, capture your RAG's logs, `build_dataset()`, chunking
  and embedding inputs, read the report, improve and compare with a baseline. With a
  step diagram, a cheat sheet of what to pass, a complete data file that uses every
  input (`full-data.json`, 100% measurement coverage) with every key explained,
  and a runnable example
  (`your-rag/` in the starter ZIP) that needs no model. Every command, output and
  score on the page is checked against a real run by the tests.

### Fixed
- A correct refusal is no longer scored as a wrong answer. For a question the
  documents cannot answer (`"answerable": false`) Exact Match, Answer F1 and ROUGE-L
  are now *not measured*, in the generation and end-to-end stages: Abstention
  Accuracy scores the reply. Before, "I don't know" got Answer F1 0 against the empty
  reference and was listed under "Queries to look at".
- A refusal (`"abstained": true`) is no longer checked against the context: Context
  Grounding and Unsupported Number Rate are *not measured* for it. Before, a RAG that
  learned to refuse correctly lost Context Grounding, and `--fail-on-regression`
  reported a regression for an improvement.

### Changed
- Scores can move for data with refusals or unanswerable questions. In the cookbook's
  `missed-evidence.json` (one question is refused) the overall score goes from 62.5
  to 63.2. Reports saved with an older version may show a difference in
  `context_grounding` or `answer_f1` when used as a `--baseline`: save a new baseline.

## [0.8.4] - 2026-11-12

### Fixed
- Windows: `RAGTitan(...)` no longer crashes with "DLL load failed while importing
  _pydantic_core: An Application Control policy has blocked this file". rag-titan
  now talks to Ollama over plain HTTP with the Python standard library, so it no
  longer needs pydantic and its compiled `_pydantic_core` file, which Smart App
  Control and company application-control policies block.
- Clearer errors when Ollama is not running ("Could not reach Ollama at ... Is
  Ollama running?"), when Ollama returns an error (its own message, like "model not
  found", is shown), and when it sends a different number of embeddings than texts.

### Changed
- `OllamaLLM` and `OllamaEmbedder` send exactly the same requests as before
  (same JSON, same tool descriptions, same host rules, `OLLAMA_HOST` and
  `OLLAMA_API_KEY` work as before). Their `.client` attribute is gone; use `.host`
  to see the server address.
- `OllamaLLM.chat()["message"]` is now a plain dict instead of an `ollama.Message`
  object. `message["content"]` and the other keys work as before; attribute access
  like `message.content` does not.

### Removed
- The `ollama` dependency, and with it `pydantic`, `pydantic-core`, `httpx`,
  `httpcore`, `anyio`, `h11` and `typing-inspection`.

## [0.8.3] - 2026-11-12

### Fixed
- Windows: `python -m rag_titan ...` now runs the command line tool, with the same
  commands and options as `rag-titan`. Use it when Smart App Control or an
  application-control policy blocks the unsigned `rag-titan.exe` launcher that pip
  creates. Before, `python -m rag_titan` failed with "is a package and cannot be
  directly executed".
- Docs: Getting started, the cookbook's Windows install steps and the Command line
  page use `python -m rag_titan` instead of `rag-titan.exe`.

## [0.8.2] - 2026-11-12

Helpers for users who already have a RAG, from a new-user test. Nothing existing
was removed or renamed.

### Added
- `rag-titan golden --questions questions.txt --files docs.md` and
  `make_golden_template()`: a first draft of your golden questions, with a
  suggested evidence sentence per question. Every record starts unvalidated, so
  `check_golden()` is not ready until a person has reviewed it. Never overwrites
  an existing file without `--force`.
- `build_dataset(chunks, runs, golden, documents)`: turns the logs of any RAG and
  your golden questions into an evaluation data file. It places chunks in their
  documents, takes labels only from the golden questions, finds gold chunk ids
  from evidence quotes and turns `[p1]` markers into citations. On the new-user
  test data, measurement coverage went from 32% to 59%.
- Docs: "Prepare golden data step by step", "Why is a value null?", "A regression
  test in plain words" with a diagram, and `build_dataset()` in "Evaluate your own RAG".

### Changed
- The `rag-titan evaluate --input` summary also prints "Queries to look at" (each
  failed query and its stage) and "Not measured" (what input would measure each
  missing part).
- Regression checks ignore latency noise: a latency counts as worse only when it is
  more than 10% and more than 5 ms slower. `find_regressions()` and
  `ReportManager.regressions()` take `latency_share=0, latency_min_ms=0` for the
  old strict rule.

## [0.8.1] - 2026-11-12

Docs-only release: no change to the Python API.

### Added
- Beginner evaluation cookbook: six runnable recipes, downloadable teaching data and
  live Ollama scripts, interactive stage walkthroughs using real evaluator results,
  and Bash/PowerShell command builders for scoring and regression checks.
- Animated terminal demos of the evaluation recipes, generated from real
  `rag-titan evaluate` output, including an end-to-end demo from golden questions
  to a scorecard.
- Animated evaluation flow image: your logs in, the score of every stage and the
  first failing stage out, drawn from a real evaluator run.
- "Choose your path" on the cookbook start page, with six steps for users who
  already have a RAG and only want to evaluate it; buttons on the Home page.

### Changed
- Docs sidebar regrouped into collapsible sections: Get started, Evaluate your RAG,
  Evaluation reference, Build a RAG, Playgrounds and Advanced.

## [0.8.0] - 2026-11-12

### Added
- Stage-by-stage evaluation for any RAG system from logged outputs and gold labels,
  without an LLM judge or new dependencies: `ChunkEvaluator`, `EmbeddingEvaluator`,
  `RetrievalEvaluator`, `RerankingEvaluator`, `AugmentationEvaluator`,
  `GenerationEvaluator` and `EndToEndEvaluator` from `rag_titan.evaluation`.
  Metrics cover chunk quality, vectors, ranking, context, answers and citations,
  latency, cost and tokens, with multi-document support.
- `RAGEvaluator`, `ScoreAggregator` and `RootCauseAnalyzer`: a weighted 0–100
  scorecard with quality gates, measurement coverage, provisional status and
  root-cause hints. Missing measurements stay unmeasured rather than scoring zero.
- `ReportManager` and `evaluate_file()`: JSON and Markdown reports, comparisons
  against a baseline and trends, with regression direction taken from the score policy.
- `rag-titan evaluate --input data.json` with `--output`, `--baseline`, `--k` and
  `--fail-on-regression` (non-zero exit on regression). Existing
  `--files` / `--questions` evaluation remains supported.
- `collect_dataset()` and `RAGTitan.evaluate_stages()` to collect and evaluate
  rag-titan runs, plus `load_golden()` for gold labels and expected evidence.
- Dataset helpers: `profile_documents()` for empty, short and duplicate documents,
  `sample_documents()` for random, stratified or risk-based samples, and
  `check_golden()` for golden-set checks and human-validation flags.
- Stage evaluation guide, metric formula reference, architecture diagram and
  runnable examples with sample data and golden questions.

## [0.7.0] - 2026-11-11

### Added
- **RAG playground** on the docs site: the real package runs in your browser
  (Pyodide 314.0.7 in a Web Worker). Pick chunkers and RAG types, ask a question,
  and every setup runs side by side on its own live flow diagram: steps light up
  in order with step numbers, loops are drawn, and clicking a step shows its input
  and output (chunks with files and scores, rewritten queries, evidence checks).
  - Recorded mode: real `gemma3:4b` replies and `nomic-embed-text` vectors,
    replayed instantly; "Evaluate all questions" gives the same report as
    `rag-titan evaluate`.
  - Live mode: your own Ollama (`OLLAMA_ORIGINS`), any question, the sample
    documents or your own pasted text.
- `rag-flow.js`: draws any RAG type from its `FLOW` (automatic layout, loops),
  so new RAG types get a diagram without JavaScript.
- `HashEmbedder` (`EMBED_PROVIDER=hash`): word-hash vectors, no model needed.
- `FunctionLLM` and `FunctionEmbedder`: any function becomes a model.
- `RecordingLLM` / `ReplayLLM` and `RecordingEmbedder` / `ReplayEmbedder`:
  record real model replies and vectors once, replay them anywhere.
- `rag_titan.playground`: `Playground`, `LivePlayground`, `record_presets()`,
  `check_presets()`; `tools/playground/record_traces.py` records the examples
  (`--check` replays them, and a test fails when they are out of date).
- Docs: Ollama Cloud setup (`OLLAMA_HOST=https://ollama.com` + `OLLAMA_API_KEY`).

### Changed
- `ollama`, `pypdf`, `python-docx` and `python-dotenv` are imported only when
  used, so the package also loads without them (for example in the browser).
  Nothing changes when they are installed.

## [0.6.1] - 2026-11-11

### Fixed
- `pip install rag-titan` no longer installs pytest: it was listed as a runtime
  dependency by mistake. It stays in the `dev` extra.

### Changed
- README shows the 0.6 features: `rag-titan evaluate` with a real report,
  `run()` / `--trace` step logs, and the Evaluating RAG page.

## [0.6.0] - 2026-11-11

### Added
- End-to-end evaluation (RAG handbook step 0): compare any ingestion with any
  RAG type on your own test questions.
  - `rag-titan evaluate --files ... --questions questions.json --rag-type simple
    adaptive --chunker word paragraph` runs every combination and prints a
    report (Recall, MRR, nDCG, answered rate, steps, p50/p95 time) and the
    questions that went wrong. `--retrieval-only --top-k 5` scores search alone.
  - `compare_setups(files, questions, setups)`, `evaluate_rag()` and
    `format_rag_report()`. Evidence is scored on the chunks given to the LLM;
    setups with the same settings share one index.
  - Retrieval metrics: `recall_at_k()`, `reciprocal_rank()`, `ndcg_at_k()`,
    `evaluate_retriever()`, `compare_retrievers()`, `format_report()`.
  - Questions file loader `load_questions()`. Evidence ids name a file
    (`"hr.pdf"`) or a page (`"hr.pdf#p4"`), so labels keep working when the
    chunker changes; each evidence counts once.
- `run(question)` on every RAG type: the answer, the chunks used (`sources`) and
  every step with its input, output and time. `describe_steps()` prints them as
  a readable log; `rag-titan ask ... --trace` shows it in the terminal.
- `FLOW` on every RAG type: its steps and the arrows between them, for flow
  diagrams. A test checks that every run follows its FLOW.
- `RAGTitan.run()`, `RAGTitan.evaluate()` and `RAGTitan.evaluate_retrieval()`.
- `BaseRetriever`, so any retriever can be used by every RAG type, and
  `DenseRetriever` (the retriever from before; `Retriever` still works).
  Results also say which retriever found them: `"retriever"` and
  `"score_trace"`, e.g. `{"dense": 0.82}`.
- `BaseRAG` and `Trace` for writing new RAG types; `CHUNKERS` in the factory.
- Example `examples/evaluate_retrieval.py` with sample policies and questions.
- Docs: "Evaluating RAG" page with an animated end-to-end flow diagram.

### Changed
- `retrieve()` raises `ValueError` for a `top_k` that is not a whole number of
  at least 1 (it returned an empty list for 0 before).
- Search results have two more keys, `"retriever"` and `"score_trace"`. Code
  that compares whole result dicts must ignore them.

## [0.5.0] - 2026-11-11

### Added
- Search results no longer hold near-copies (chunking handbook 2.4). With
  overlap, neighbouring chunks share text, so a search could return the same
  passage twice. The retriever now fetches twice as many results and drops one
  that overlaps a better result from the same file by at least half of the
  shorter chunk, using the chunk offsets.
- Setting `DEDUPE_OVERLAP` (default `0.5`; `off` keeps every result), and
  `Retriever(..., dedupe_overlap=0.5)`.
- `rag_titan.retrieval.overlap_fraction()` and `remove_duplicates()`.

### Changed
- Retrieval returns different results than 0.4.x when chunks overlap: fewer
  near-copies, more different passages. Set `DEDUPE_OVERLAP=off` for the old
  behaviour.

### Fixed
- Docs site: the 0.4.0 docs were not published, because a docstring
  (`BaseChunker.chunk`) was read as a broken link in the API reference.

## [0.4.0] - 2026-11-11

### Added
- Chunk offsets (chunking handbook section 1): every chunk gets
  `start_offset` and `end_offset`, so `document["text"][start:end]` is where it
  comes from.
  - Exact for the character, word, recursive, sentence, paragraph, heading and
    page chunkers, even in very repetitive text.
  - `TokenChunker` and chunkers you write yourself get offsets by searching for
    each chunk in order (`None` when a chunk cannot be found).
- `page_numbers` on chunks of documents with pages (PDFs), and `section_path`
  on chunks of documents with headings, with any chunker.
- The answer context shows where each chunk comes from, for example
  `[chunk_4] Source: handbook.pdf, page 3, section: Leave policy > Sick leave`.
- `BaseChunker.split_spans(text)`: override it in your own chunker to report
  exact positions.
- New modules: `rag_titan.chunking.offsets`, `rag_titan.chunking.locations` and
  `rag_titan.chunking.headings`.

### Changed
- The answer prompt lets the LLM cite pages, such as `[chunk_0, page 3]`.
- The Markdown heading rules moved to `rag_titan.chunking.headings`; importing
  them from `heading_chunker` still works. Chunk text is unchanged.

## [0.3.1] - 2026-11-10

### Added
- Docs: a "Chunk playground" page. Try the chunkers on your own text in the
  browser, load example texts with one click, and follow "things to try".
- Docs: an animated diagram for each of the 8 chunkers, showing it run on a
  real text one chunk at a time, with the overlap highlighted.
- `tools/diagrams/`: draws those diagrams from the chunkers' real output, and
  `--check` fails when a diagram no longer matches the code. Not part of the
  package.

### Changed
- README: links to the chunk playground and the chunking guide.
- Docs: the chunking page links to the playground instead of embedding it.

## [0.3.0] - 2026-11-10

### Added
- Structure-aware chunking (chunking handbook section 3), in
  `rag_titan.chunking.structure_aware`:
  - `SentenceChunker`: packs whole sentences.
  - `ParagraphChunker`: packs whole paragraphs; a long one falls back to
    sentences, then words.
  - `HeadingChunker`: never mixes two sections and starts each chunk with its
    heading path, for example "Leave policy > Sick leave" (`include_path=False`
    keeps the original heading lines instead).
  - `PageChunker`: never puts two PDF pages in one chunk.
  - `split_sentences()` and `split_paragraphs()`: no library needed; handle
    abbreviations, initials, list numbers, decimals and CJK/Hindi end marks,
    and never lose a character.
- Settings: `CHUNKER=sentence`, `paragraph`, `heading` or `page`.
- `TextLoader` for `.txt`, `.md` and `.markdown` files.
- `rag_titan.chunking.packing.pack()`: the shared "whole pieces up to a size"
  step, now also used by `RecursiveChunker` (same output as before).
- Docs: a "Structure-aware chunkers" section on the Chunking methods page, and
  sentence and paragraph modes in the chunk playground.

### Changed
- Loaders keep the document's structure. DOCX paragraphs are separated by a
  blank line and Word headings become Markdown headings (`#`, `##`, ...); PDF
  pages are separated by a page break (`\f`) instead of a space.
  - `WordChunker` gives the same chunks as before, except that DOCX headings now
    add `#` marks.
  - `CharacterChunker`, `TokenChunker` and `RecursiveChunker` see the real
    paragraphs, so their chunks of PDF and DOCX files differ from 0.2.x.
    Re-index your files after upgrading.

## [0.2.1] - 2026-11-10

### Added
- Docs: a "Chunking methods" page that explains every chunker with
  formulas (stride, chunk count, overlap cost), runnable examples with real
  output, three animated diagrams, and an interactive chunk playground that
  runs in the browser.

### Changed
- Docs: "Building blocks" links to the new page instead of repeating it; the
  docs site can now show maths.

### Fixed
- README: the PyPI version badge showed an old cached version.

## [0.2.0] - 2026-11-10

### Added
- Fixed-length chunking (chunking handbook section 2):
  - `CharacterChunker`: fixed windows of characters, text kept exactly.
  - `TokenChunker`: fixed windows of model tokens. Uses tiktoken
    (`pip install "rag-titan[tokens]"`) or your own tokenizer with
    `encode()` / `decode()`.
  - `RecursiveChunker`: splits on paragraphs, lines, sentences and words
    before cutting, with whole-piece overlap; counts characters or tokens.
  - `fixed_windows()`: the shared sliding-window helper.
  - `count_windows()`: how many chunks a text makes, to see the cost of overlap.
- Settings: `CHUNKER=character`, `token` or `recursive`, and `CHUNK_ENCODING`.
- Optional install extra `tokens` (tiktoken).

### Changed
- Chunkers are grouped by family: fixed-size chunkers live in
  `rag_titan.chunking.fixed_size`. `from rag_titan.chunking import ...` and the
  old `rag_titan.chunking.word_chunker` path keep working.
- `WordChunker` is built on `fixed_windows()`; its output is unchanged.
- Docs: fixed-length chunkers, overlap cost, settings for every chunker, and
  where new chunkers go.
- README: banner header, a short summary, and links to the docs site.
- README and docs: a clear "Supported RAG types" table (simple, adaptive) and a
  separate list of planned RAG types.
- Docs: logo and favicon, banner on the home page.
- Fixed the number of LLM calls for adaptive RAG in the docs and diagram (2 to 5).

## [0.1.0] - 2026-11-10

### Added
- First release of `rag-titan`.
- RAG types: `SimpleRAG` and `AdaptiveRAG`.
- `RAGTitan` class: index files and ask questions in two lines.
- `rag-titan` command line tool (`ask` and `chat`).
- Building blocks: PDF/DOCX loaders, word chunker, Ollama LLM and embedder,
  in-memory vector store, keyword reranker, grounded generator.
- Tool-calling `BaseAgent` with an example `MathAgent`.
- Tests that run without Ollama, docs site, and PyPI publish workflow.
- Animated flow diagrams (SVG) for every capability, with worked examples.
