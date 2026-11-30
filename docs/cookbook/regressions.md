# 3. Catch regressions

**Goal:** compare a candidate run with a saved baseline and stop automation when
metrics get worse. **Before you start:** install the starter kit using
[recipe 1](first-evaluation.md). These commands run without a model.

A **regression** is a measured result becoming worse than the baseline beyond the
comparison tolerance and, when the data allows, beyond the noise of the questions you
asked ([see below](#small-test-sets-real-change-or-noise)). The comparator checks
individual metrics, not only the weighted overall score.

## A regression test in plain words

Think of two exam results. The **baseline** is the report of a run you trust. The
**candidate** is the report of a new run, after you changed a model, a prompt or a
chunk size. rag-titan compares the two **metric by metric**. If any metric got worse
by more than a small tolerance, that is a **regression**, and with
`--fail-on-regression` the command exits with code **1** instead of 0.

![A regression check: baseline and candidate are compared metric by metric; worse means exit code 1, not worse means exit code 0](../assets/images/regression-check.svg)

Why the exit code matters: CI systems such as GitHub Actions treat exit code 1 as a
failed step, so a worse RAG cannot be merged by accident.

## What you will see

![Catching a regression against a saved baseline](../assets/images/eval-terminal/regressions.svg)

The terminal replays the **real output** of this recipe's commands on the starter data.

## 1. Save the known baseline

```bash
rag-titan evaluate --input sample.json --output baseline.json --k 3
```

Keep this report. A baseline is a **report**, not the original `sample.json` data.
Use a separate output filename for each candidate so you do not overwrite it.

## 2. Prove that an unchanged run passes

```bash
rag-titan evaluate --input sample.json --output unchanged.json --baseline baseline.json --k 3 --fail-on-regression
```

The summary ends with:

```text
Regressions against the baseline: none
```

The process exits with code **0**, meaning this comparison passed.

## 3. Compare the broken candidate

<div class="cb-command" data-input="missed-evidence.json" data-output="candidate.json" data-compare="true">
<p>Enable JavaScript to customize the comparison, or use the command below.</p>
</div>

```bash
rag-titan evaluate --input missed-evidence.json --output candidate.json --baseline baseline.json --k 3 --fail-on-regression
```

The report lists regressions including `retrieval.recall_at_k`. The process exits
with code **1**. This failure is intentional: the candidate misses the leave-policy
evidence. Both `candidate.json` and `candidate.md` are saved before the process exits,
so you can inspect what happened.

Immediately after that command, inspect its exit code:

=== "macOS / Linux"

    ```bash
    echo $?
    ```

=== "Windows PowerShell"

    ```powershell
    $LASTEXITCODE
    ```

Expected: `1`. Check it immediately; a later command can replace the saved exit code.
Remove `--fail-on-regression` when you want a report without deliberately failing
the command. Without that flag, regressions are still listed.

## 4. Read exactly what changed

Save this as `compare_reports.py` in the starter folder:

```python
import json
from pathlib import Path

from rag_titan.evaluation import ReportManager

baseline = json.loads(Path("baseline.json").read_text(encoding="utf-8"))
candidate = json.loads(Path("candidate.json").read_text(encoding="utf-8"))

for change in ReportManager().regressions(candidate, baseline):
    print(f"{change['metric']}: {change['baseline']:.3f} -> {change['current']:.3f}")
```

Run it:

```bash
python compare_reports.py
```

You will see `retrieval.recall_at_k: 1.000 -> 0.500`, among other changes. A lower
latency is better; a lower recall is worse. The package uses each metric's scoring
policy to choose its direction.

## 5. Use the same command in automation

After your pipeline produces a new `candidate-data.json`, run:

```bash
rag-titan evaluate --input candidate-data.json --output candidate-report.json --baseline baseline.json --k 3 --fail-on-regression
```

A CI job that respects non-zero exit codes will fail when the comparison fails.
Retain the JSON and Markdown reports as artifacts, including on failure. Do not
append `|| true`, because that hides the failing exit code.

Before relying on this gate:

- Use the same questions, gold labels, K, scoring policy and package version.
- Check that the new data has all expected queries, stages and labels. Missing
  metrics are not automatically regressions: only comparable numeric measurements
  present in both reports are checked.
- Know which rule judged each metric. From 0.16.0, a metric that is an average of
  per-question values, in two reports with at least 20 questions in common, counts as worse
  only if the change is also beyond noise. Everything else uses the fixed tolerance.
- Review noisy latency or cost changes across repeated live runs. The CLI uses the
  default tolerance: 0.02 absolute for quality metrics, 2% relative for cost and
  tokens. Timings jitter between runs, so a **latency** only counts as worse when
  it is more than **10% and more than 5 ms** slower (7.2 ms → 7.55 ms is noise).
- Inspect reranking *gain* metrics in context: improving retrieval can leave less
  improvement for the reranker and reduce its measured gain.
- Promote a new baseline only after reviewing its failures and coverage.

The Python API accepts a custom tolerance:

```python
changes = ReportManager().regressions(candidate, baseline, tolerance=0.05)
```

This is **0.05 absolute** for quality metrics and **5% relative** for telemetry;
it is not a universal “five percent score drop” rule. To count every slower
timing, also pass `latency_share=0, latency_min_ms=0`.

## Small test sets: real change or noise?

With few questions, a score moves by luck: a search that loses 3 questions out of 56 may
have been unlucky, and the next run would lose none. A fixed tolerance cannot tell. From
0.16.0, when both reports keep the per-question values behind a metric and share **at least
20 questions**, rag-titan compares the **same questions one by one** (a paired bootstrap, see
the [analysis reference](../analysis-reference.md#regressions-beyond-noise)). A metric is a
regression only if it is worse by more than the tolerance **and** the whole range of the change is
on the worse side. A change that is larger than the tolerance but not beyond the noise is not a
regression: it is listed apart.

Try it with the `weakness-map` folder of the starter kit. Run `python make_data.py` there
first. The small set is every fourth question: 56 questions. The second run has a flaky search
that loses 3 of them:

```bash
rag-titan evaluate --input data-small.json --output small.json --k 5
rag-titan evaluate --input data-small-wobble.json --output wobble.json --baseline small.json --k 5 --fail-on-regression
```

The second command prints (the queries to look at and the not-measured notes are left out):

```text
$ rag-titan evaluate --input data-small-wobble.json --output wobble.json --baseline small.json --k 5 --fail-on-regression
Reports saved: wobble.json and wobble.md
Overall score: 72.3/100 (Good)
Status: Provisional | Measurement coverage: 68%
First failing stage: augmentation
Regressions against the baseline: none
Moved, but within the noise of these questions: retrieval.recall_at_k, retrieval.hit_at_k, retrieval.mrr_at_k, retrieval.ndcg_at_k, retrieval.average_precision_at_k, retrieval.token_recall, retrieval.complete_evidence_recall, reranking.ndcg_at_k, reranking.mrr_at_k, augmentation.context_recall, augmentation.context_sufficient, generation.answer_precision, generation.answer_recall, generation.answer_f1, generation.rouge_l_f1, generation.required_fact_coverage, generation.abstention_accuracy, end_to_end.answer_f1
```

Recall at 5 fell from 0.943 to 0.887, about 0.06 and more than the 0.02 tolerance, so the old rule would have called it
a regression and failed the command. Three questions out of 56 are within what luck can do, so
rag-titan lists the change as *moved, but within the noise of these questions* and the
command exits with code **0**. Lose 5 questions instead of 3 and the same comparison reports a regression.

| Situation | Rule used |
|---|---|
| The metric is an average of per-question values in both reports, and 20 or more questions are in both | worse by more than the tolerance **and** beyond noise |
| Latency, cost, chunking and embedding numbers (no per-question values) | the fixed tolerance, as before |
| Fewer than 20 questions in common | the fixed tolerance, as before |

Each regression says which rule judged it: `"basis": "paired"` (with the `"interval"` of the
change) or `"basis": "tolerance"`. The Markdown report shows it in a *Check* column.

```python
found = ReportManager().compare_with_baseline(candidate, baseline)
found["regressions"]     # worse, beyond noise (or beyond tolerance where noise cannot be measured)
found["within_noise"]    # moved by more than the tolerance, but not beyond noise
```

With 200 or more questions, a change larger than the tolerance is nearly always beyond noise
too: this rule matters most for small golden sets. To catch smaller drops, add questions.
`ReportManager().regressions()` keeps the fixed rule.

**Next:** [bring logs from another RAG](any-rag.md), or
[collect a live rag-titan run](live-pipeline.md).
