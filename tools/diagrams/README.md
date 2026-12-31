# Chunker diagrams

`make_chunk_diagrams.py` draws one animated SVG per chunker into
`docs/assets/images/chunkers/`. It **runs the real chunkers** on the example
text, so every chunk in a diagram is real output. These files are not part of
the package.

```bash
pip install -e ".[tokens]"                                   # the token diagram needs tiktoken
python tools/diagrams/make_chunk_diagrams.py                 # draw all diagrams
python tools/diagrams/make_chunk_diagrams.py word token      # draw only some
python tools/diagrams/make_chunk_diagrams.py --check         # fail if any is out of date
```

Run `--check` after changing a chunker. If it fails, the chunker's output
changed: redraw the diagrams and look at them before committing.

| File              | What it does                                                  |
|-------------------|---------------------------------------------------------------|
| `specs.py`        | the example text, and for each chunker its units and chunks   |
| `render.py`       | turns a spec into the animated SVG (timing, highlights)       |
| `svg_parts.py`    | drawing helpers in the docs' house style (boxes, cards, text) |
| `make_chunk_diagrams.py` | the command: draws, or checks with `--check`           |

Each diagram shows the text cut into the chunker's units. The chunks are then
built one at a time: an orange frame marks the units of the chunk being made,
filled orange marks the overlap repeated from the chunk before, and the chunk
appears in the list below. With "reduce motion" turned on, all chunks are shown
at once.

# Terminal demos of the evaluation cookbook

`make_terminal_demos.py` draws the animated terminals in
`docs/assets/images/eval-terminal/`. It **runs the real** `rag-titan evaluate`
and `inspect_report.py` on the cookbook starter data, so every line is real output.

```bash
python tools/diagrams/make_terminal_demos.py           # draw all demos
python tools/diagrams/make_terminal_demos.py --check   # fail if any is out of date
python tools/diagrams/make_terminal_demos.py --live    # redraw the end-to-end demo
```

The end-to-end demo (`end-to-end.svg`) runs the live Ollama script, so its answers
change between runs: it is redrawn only with `--live` (Ollama running, `gemma3:4b`
and `nomic-embed-text` pulled) and `--check` skips it.

Run `--check` after changing the evaluator or the starter data. `terminal_svg.py`
draws the terminal (typing, line timing, colours) in the style of `cli.svg`.

The two demos of recipe 8 (`golden-cli.svg`, `golden-python.svg`, defined in
`golden_demos.py`) replay a real golden-set run from
`docs/assets/cookbook/generate/recorded-replies.sqlite`, with Ollama pointed at a closed
port, so they redraw in seconds and `--check` covers them. When the generator's prompts
change, the replies no longer match (`tests/test_golden_quickstart.py` fails): run the
recipe again with Ollama, copy its `.rag_titan_eval/cache.sqlite` over the replies file,
redraw the demos and run `python tools/cookbook/build_generate_kit.py` to rebuild the
download.

The judge demo (`golden-judge.svg`) replays recipe 8's golden set judged by `gemma4:latest` and
`gemma3:4b`. The judge asks Ollama for each model's digest, so the demo points Ollama at
`recorded_ollama.py`: it serves the recorded digests (`recorded-models.json`) and refuses every
chat request. When the judge's prompts change, `tests/test_golden_judge_replay.py` fails:
judge the set again with Ollama (`rag-titan golden judge golden.json --files docs/` in a replay
of the recipe), copy its cache over `recorded-replies.sqlite`, update `recorded-models.json`
from `ollama list`'s `/api/tags`, then redraw the demos, rebuild the download and update the
output quoted in `docs/golden-judge.md`.

The two brief demos (`brief-cli.svg`, `brief-python.svg`) replay recipe 8's set made with
`docs/assets/cookbook/generate/golden-brief.md` and then judged with it, from the same
recorded replies; `tests/test_golden_brief_replay.py` checks the replay and the numbers
`docs/golden-brief.md` quotes. To record them again, run the two commands of `brief-cli` with
Ollama in a copy of the kit, and copy its cache over `recorded-replies.sqlite`.

The score demo (`golden-score.svg`) judges recipe 8's set from the same recording (the judge
demo's replies), then runs `golden score`, `golden critical --from-risks` and `golden split`,
which use no model; `tests/test_golden_diagrams.py` checks the numbers
`docs/golden-score.md` quotes.

The answer-keys demo (`golden-keys.svg`) starts from the same judged set, then replays
`golden suggest` and `golden distractors` (gemma4) and `golden from-report` on
`recorded-report.json`, the report of a real `rag-titan evaluate` of recipe 8's set (gemma3:4b,
nomic-embed-text), with gemma3:4b writing and qwen3:4b checking;
`tests/test_golden_diagrams.py` checks the numbers `docs/golden-answer-keys.md` quotes. The
report is an input and is not recorded again by the script below: to renew it, run
`rag-titan evaluate --golden golden.json --files docs/*.md --output recorded-report.json` with
Ollama in a replay of the recipe.

**Record them all again in one go** after a prompt of the generator or the judge changes:

```bash
python tools/diagrams/record_golden_replies.py   # Ollama with gemma3:4b, qwen3:4b, gemma4:latest
```

It runs recipe 8 and the brief flow against Ollama (only the replies that changed are asked),
then replays both with no model and deletes the replies no flow uses any more. After it, redraw
the demos and diagrams, rebuild the download and update the output the pages quote.

# Evaluation flow image

`make_eval_flow.py` draws `docs/assets/images/eval-flow.svg`: your RAG → your logs →
`rag-titan evaluate` → the score of every stage → the first failing stage and a hint.
It **runs the real evaluator** on `missed-evidence.json`, so every score is real.

```bash
python tools/diagrams/make_eval_flow.py           # draw the image
python tools/diagrams/make_eval_flow.py --check   # fail if it is out of date
```

# Brief diagram

`make_brief_flow.py` draws `docs/assets/images/brief-flow.svg` for
[Write a brief](../../docs/golden-brief.md): a sample brief on recipe 8's three policies, the
passages its Focus and Skip pick, the lines the writer's prompt gets and its Out of scope
topics. It **runs the real brief code**, so every pick in the image is real; the questions the
models write are not drawn.

```bash
python tools/diagrams/make_brief_flow.py           # draw the image
python tools/diagrams/make_brief_flow.py --check   # fail if it is out of date
```

# Golden data diagrams

`make_golden_flow.py` draws `docs/assets/images/golden-flow.svg` for the README, the home page
and recipe 8: documents → a model writes → another model checks → `golden.json` → two blind
judges → a person reviews → evaluate. `make_judge_flow.py` draws
`docs/assets/images/judge-flow.svg` for [Judge your golden set](../../docs/golden-judge.md):
code checks, judge A and B, the comparison, the adjudicator and the status, with a real fix.
`make_auto_flow.py` draws `docs/assets/images/auto-flow.svg` for the command line page, the
README, the home page and recipe 8: `rag-titan evaluate --auto --judge`, with the trust line
that command prints for recipe 8 (the RAG's own score is not drawn). `make_score_flow.py`
draws `docs/assets/images/score-flow.svg` for [Score your golden set](../../docs/golden-score.md):
the five parts of `rag-titan golden score`, the score, stage readiness, critical questions
and the split, for recipe 8's judged set with the kit's brief. `make_keys_flow.py` draws
`docs/assets/images/keys-flow.svg` for [Richer answer keys](../../docs/golden-answer-keys.md):
suggest, review, scoring, sizes, distractors and from-report, with the golden-keys demo's run.

All five get their numbers from `golden_replay.py`, which **replays recipe 8's recorded run**
(generation, then the judge, as in the terminal demos), so every count is real and no model
runs. `golden_flow_parts.py` holds the shared cards, chips and arrows.

```bash
python tools/diagrams/make_golden_flow.py           # draw the images
python tools/diagrams/make_judge_flow.py
python tools/diagrams/make_golden_flow.py --check   # fail if one is out of date
python tools/diagrams/make_judge_flow.py --check
python tools/diagrams/make_auto_flow.py             # and --check
python tools/diagrams/make_score_flow.py            # and --check
python tools/diagrams/make_keys_flow.py             # and --check
```

# Complete guide: the step diagram and its terminal

`make_eval_steps.py` draws `docs/assets/images/eval-steps.svg`: the seven steps of
[the complete guide](../../docs/cookbook/complete-guide.md), who does each one and
what it produces. The two scores in the last step are read from the **real run** of
the guide's example (`docs/assets/cookbook/your-rag/expected/complete-run.txt`,
written by `tools/cookbook/build_examples.py`).

```bash
python tools/cookbook/build_examples.py            # first: run the example, save its output
python tools/diagrams/make_eval_steps.py           # draw the image
python tools/diagrams/make_eval_steps.py --check   # fail if it is out of date
```

The guide's terminal (`eval-terminal/complete-guide.svg`) is one of the demos of
`make_terminal_demos.py`: it runs the kit in `docs/assets/cookbook/your-rag/`.
