# RAG Pipeline Evaluation

Generated: (the date of your run)

## Executive scorecard

**Overall: 67.0/100 - Average**

**Assessment: Action Required** · **Measurement coverage: 68%**

Several checks need improvement before wider use. One or more critical quality checks failed. This is a provisional score because evaluation data is incomplete.

| Pipeline stage | Score / 100 | Rating | Measurement coverage |
|---|---:|---|---:|
| Document preparation | 96.3 | Excellent | 56% |
| Semantic indexing | N/A | Not Evaluated | 0% |
| Information search | 60.7 | Average | 100% |
| Search ordering | 71.8 | Good | 100% |
| Answer context | 66.7 | Average | 85% |
| Answer quality | 69.4 | Average | 63% |
| User experience | 51.5 | Needs Improvement | 50% |

### Improvement priorities

- User experience: 51.5/100
  - The response differs from the reference answer's wording or details.
  - The generated answer does not exactly match the reference wording.
- Information search: 60.7/100
  - Retrieved chunks contain unnecessary text or miss evidence.
  - The search returns extra irrelevant chunks.
- Answer context: 66.7/100
  - The final prompt contains substantial irrelevant context.
  - The final prompt lacks information required for a complete answer.
- **Quality check:** Answer context: context sufficient is below the recommended minimum.

*Ratings apply only to the measured criteria on this test set. Measurement coverage is not statistical confidence. A high score is not a production certification.*

## Summary

```text
Overall 67 / 100 (Average)  [64 to 70]      222 questions
Task success 0.80 [0.74 to 0.84]  (177 of 222)

Where answers are lost (210 answerable questions)
  chunking 1.00 -> retrieval 0.79 -> reranking 1.00 -> context 1.00 -> generation 1.00
  most lost at retrieval: 45 of 45 lost questions; a perfect retrieval would lift
      success to 1.00

Weakest areas
  1. topic=Paris office: 30 of 40 fail as RETRIEVAL_MISS (also accounts for the
      RETRIEVAL_MISS failures of task_type=fact)
       try: check that the documents of this topic were parsed and indexed: search finds
           nothing of it; then try keyword search (rag-titan index --files <the
           documents of this topic>, then retriever="hybrid")
  2. task_type=multi_hop: 10 of 30 fail as RETRIEVAL_PARTIAL (also accounts for the
      RETRIEVAL_PARTIAL failures of topic=Paris office)
       try: search more than once, or search several rewrites of the question
           (rag_type="iterative" or "rag_fusion")

Right or wrong was decided by word matching for 210 of 222 questions (no judge model).
```

## Confidence

Ranges hold the true score with 95% confidence, given only these 222 questions.

| Measure | Value | Range |
|---|---:|---|
| Task success | 0.797 | [0.740 to 0.845] |
| Overall score | | [64.0 to 70.0] |
| Score of chunking | | does not depend on the questions |
| Score of retrieval | | [57.0 to 64.6] |
| Score of reranking | | [69.1 to 74.8] |
| Score of augmentation | | [62.9 to 70.5] |
| Score of generation | | [66.3 to 72.3] |
| Score of end to end | | [48.0 to 55.0] |
| retrieval.recall_at_k | | [0.762 to 0.860] |
| retrieval.hit_at_k | | [0.786 to 0.886] |
| generation.answer_f1 | | [0.583 to 0.659] |

## Where answers are lost

| Stage | Reached | Kept | Lost | Rate | Success if perfect |
|---|---:|---:|---:|---:|---:|
| chunking | 210 | 210 | 0 | 1.00 | 0.79 |
| retrieval | 210 | 165 | 45 | 0.79 | 1.00 |
| reranking | 165 | 165 | 0 | 1.00 | 0.79 |
| context | 165 | 165 | 0 | 1.00 | 0.79 |
| generation | 165 | 165 | 0 | 1.00 | 0.79 |

## By task type

| Value | Questions | Pass rate | Range |
|---|---:|---:|---|
| fact | 180 | 0.81 | [0.74 to 0.86] |
| multi_hop | 30 | 0.67 | [0.49 to 0.81] |
| unanswerable *(under 30: not ranked)* | 12 | 1.00 | [0.76 to 1.00] |

## By topic

| Value | Questions | Pass rate | Range |
|---|---:|---:|---|
| Berlin office | 42 | 0.93 | [0.81 to 0.98] |
| Madrid office | 38 | 0.97 | [0.87 to 1.00] |
| Oslo office | 34 | 0.97 | [0.85 to 0.99] |
| Paris office | 40 | 0.05 | [0.01 to 0.17] |
| Rome office | 36 | 0.97 | [0.86 to 1.00] |
| Vienna office | 32 | 0.97 | [0.84 to 0.99] |

## Can the documents answer the question?

| Value | Questions | Pass rate | Range |
|---|---:|---:|---|
| no (the right reply is to decline) *(under 30: not ranked)* | 12 | 1.00 | [0.76 to 1.00] |
| yes | 210 | 0.79 | [0.73 to 0.84] |

## Weakest areas

| Slice | Failure | Count | z | Excess | What to try |
|---|---|---:|---:|---:|---|
| topic=Paris office *(also accounts for the RETRIEVAL_MISS failures of task_type=fact)* | RETRIEVAL_MISS | 30 of 40 | 11.4 | 28.9 | check that the documents of this topic were parsed and indexed: search finds nothing of it; then try keyword search (`rag-titan index --files <the documents of this topic>, then retriever="hybrid"`) |
| task_type=multi_hop *(also accounts for the RETRIEVAL_PARTIAL failures of topic=Paris office)* | RETRIEVAL_PARTIAL | 10 of 30 | 8.2 | 10.0 | search more than once, or search several rewrites of the question (`rag_type="iterative" or "rag_fusion"`) |

## Failed questions by cause

### RETRIEVAL_MISS (35)

- `f2-4`: I need to find out the notice period for Berlin office.
  - expected: The notice period for Berlin office is 30 weeks.
  - answered: I could not find that in the documents.
  - evidence: The notice period for Berlin office is 30 weeks.
- `f3-0`: What is the vacation days for Paris office?
  - expected: The vacation days for Paris office is 15 days.
  - answered: I could not find that in the documents.
  - evidence: The vacation days for Paris office is 15 days.
- `f3-1`: Tell me the vacation days for Paris office.
  - expected: The vacation days for Paris office is 15 days.
  - answered: I could not find that in the documents.
  - evidence: The vacation days for Paris office is 15 days.
- `f3-2`: Please give me the vacation days for Paris office.
  - expected: The vacation days for Paris office is 15 days.
  - answered: I could not find that in the documents.
  - evidence: The vacation days for Paris office is 15 days.
- `f3-3`: For Paris office, what is the vacation days?
  - expected: The vacation days for Paris office is 15 days.
  - answered: I could not find that in the documents.
  - evidence: The vacation days for Paris office is 15 days.
- ... and 30 more (see the JSON report)

### RETRIEVAL_PARTIAL (10)

- `m0`: Compare the vacation days for Berlin office and Paris office
  - expected: The vacation days for Berlin office is 14 days. The vacation days for Paris office is 15 days.
  - answered: I could not find that in the documents.
  - evidence: The vacation days for Berlin office is 14 days.
  - evidence: The vacation days for Paris office is 15 days.
- `m5`: Compare the vacation days for Paris office and Madrid office
  - expected: The vacation days for Paris office is 15 days. The vacation days for Madrid office is 16 days.
  - answered: I could not find that in the documents.
  - evidence: The vacation days for Paris office is 15 days.
  - evidence: The vacation days for Madrid office is 16 days.
- `m6`: Compare the vacation days for Paris office and Rome office
  - expected: The vacation days for Paris office is 15 days. The vacation days for Rome office is 17 days.
  - answered: I could not find that in the documents.
  - evidence: The vacation days for Paris office is 15 days.
  - evidence: The vacation days for Rome office is 17 days.
- `m7`: Compare the vacation days for Paris office and Oslo office
  - expected: The vacation days for Paris office is 15 days. The vacation days for Oslo office is 18 days.
  - answered: I could not find that in the documents.
  - evidence: The vacation days for Paris office is 15 days.
  - evidence: The vacation days for Oslo office is 18 days.
- `m8`: Compare the vacation days for Paris office and Vienna office
  - expected: The vacation days for Paris office is 15 days. The vacation days for Vienna office is 19 days.
  - answered: I could not find that in the documents.
  - evidence: The vacation days for Paris office is 15 days.
  - evidence: The vacation days for Vienna office is 19 days.
- ... and 5 more (see the JSON report)

## Label and method caveats

- Right or wrong was decided by word matching for 210 of 222 questions (no judge model).

## Chunking (Document preparation)

| Metric | Value |
|---|---:|
| chunk_count | 12 |
| total_source_tokens | 702 |
| coverage | 1.0000 |
| overlap_ratio | 0.0000 |
| mean_chunk_tokens | 58.5000 |
| min_chunk_tokens | 57 |
| max_chunk_tokens | 60 |
| size_cv | 0.0256 |
| evidence_completeness | 1.0000 |
| evidence_fragmentation | 1.0000 |
| lexical_cohesion | 0.2505 |
| lexical_boundary_clarity | 0.9545 |
| lexical_chunk_stickiness | 0.7000 |

## Retrieval (Information search)

| Metric | Value |
|---|---:|
| query_count | 222 |
| precision_at_k | 0.1857 |
| recall_at_k | 0.8095 |
| f1_at_k | 0.2982 |
| hit_at_k | 0.8333 |
| mrr_at_k | 0.7262 |
| ndcg_at_k | 0.7358 |
| average_precision_at_k | 0.7024 |
| token_recall | 0.8095 |
| token_precision | 0.0279 |
| token_iou | 0.0279 |
| complete_evidence_recall | 0.8095 |

## Reranking (Search ordering)

| Metric | Value |
|---|---:|
| query_count | 222 |
| ndcg_at_k | 0.7358 |
| ndcg_gain | 0.0000 |
| mrr_at_k | 0.7262 |
| mrr_gain | 0.0000 |
| precision_at_k | 0.1857 |
| precision_gain | 0.0000 |
| first_relevant_rank_change | 0.0000 |
| candidate_set_preservation_rate | 1.0000 |

## Augmentation (Answer context)

| Metric | Value |
|---|---:|
| query_count | 222 |
| context_precision | 0.0279 |
| context_recall | 0.8095 |
| context_noise | 0.9721 |
| context_sufficient | 0.7857 |
| duplicate_ratio | 0.0000 |
| evidence_edge_placement | 0.8429 |

## Generation (Answer quality)

| Metric | Value |
|---|---:|
| query_count | 222 |
| exact_match | 0.0952 |
| answer_precision | 0.5208 |
| answer_recall | 0.8069 |
| answer_f1 | 0.6196 |
| rouge_l_f1 | 0.6196 |
| required_fact_coverage | 0.7857 |
| citation_recall | 0.0000 |
| abstention_accuracy | 0.7973 |
| context_grounding | 1.0000 |
| unsupported_number_rate | 0.0000 |

## End to end (User experience)

| Metric | Value |
|---|---:|
| query_count | 222 |
| answer_exact_match | 0.0952 |
| answer_f1 | 0.6196 |

## Diagnostic hints

First failing stage: **augmentation**

- augmentation / context_sufficient = 0.79 (minimum 0.9): Pack all the supporting evidence into the context, within the budget.
- generation / answer_f1 = 0.62 (minimum 0.75): Compare the answers with the references: check the prompt and the LLM.
