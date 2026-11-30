"""Tests for evaluate_any(): any RAG system, scored on every stage it shows."""

import random

import pytest
from fault_pipeline import _answer, _embed, _vectors, corpus, golden, run_pipeline

from rag_titan.chunking import WordChunker
from rag_titan.embeddings import HashEmbedder
from rag_titan.evaluation import RAGEvaluator, analyze, evaluate_any

DOCUMENTS, FACTS = corpus()
RECORDS = golden(FACTS)
# faults an outside system can show: the embedding and chunking faults need the full index
SAME = ["healthy", "single_shot", "reverse_rerank", "truncated_context", "ignores_context",
        "always_refuses", "never_abstains"]


def outside_rag(fault, keys=("retrieved", "reranked", "context")):
    """The fault pipeline seen from outside: it returns only texts and file names, no ids."""
    sources = [{"source": name, "text": text} for name, text in DOCUMENTS.items()]
    size = 7 if fault == "small_chunks" else 60
    chunks = [{"id": c["id"], "text": c["text"], "doc_id": c["source"]}
              for c in WordChunker(chunk_size=size, overlap=0).chunk(sources)]
    embedder, by_id = HashEmbedder(), {c["id"]: c for c in chunks}
    vectors, rng = _vectors(chunks, embedder, fault, 0), random.Random(0)

    def texts(ids):
        return [{"text": by_id[i]["text"], "doc_id": by_id[i]["doc_id"]} for i in ids]

    def rag(question):
        run = _answer({"id": None, "question": question}, chunks, vectors,
                      _embed(question, embedder, fault, 0), (fault, ()), rng)
        output = {"answer": run["answer"], "abstained": run["abstained"]}
        lists = {"retrieved": "retrieved_ids", "reranked": "reranked_ids", "context": "context_ids"}
        output.update({key: texts(run[lists[key]]) for key in keys})
        return output
    return rag


def by_ids(fault):
    """The 0.16.0 path: the pipeline's own chunk ids and its whole chunk list."""
    data = run_pipeline(fault, records=RECORDS)
    report = RAGEvaluator(k=5).evaluate(**data)
    return report, analyze(report, data, RECORDS, k=5)


@pytest.mark.parametrize("fault", SAME)
def test_texts_only_give_the_same_diagnosis_as_the_pipelines_own_ids(fault):
    report, analysis = by_ids(fault)
    outside = evaluate_any(outside_rag(fault), RECORDS, documents=DOCUMENTS, show=False)
    assert outside["analysis"]["codes"] == analysis["codes"]
    assert outside["analysis"]["task_success"] == analysis["task_success"]
    for metric in ("recall_at_k", "hit_at_k", "mrr_at_k"):
        assert outside["retrieval"]["summary"][metric] == \
            pytest.approx(report["retrieval"]["summary"][metric]), metric


def test_chunking_is_never_judged_from_the_returned_chunks_alone():
    outside = evaluate_any(outside_rag("small_chunks"), RECORDS, documents=DOCUMENTS,
                           show=False)
    assert "chunking" not in outside and "CHUNKING_SPLIT" not in outside["analysis"]["codes"]
    assert "chunking" in outside["analysis"]["coarser"]


def test_an_answer_only_system_is_scored_on_its_answers():
    rag = outside_rag("healthy", keys=())
    report = evaluate_any(lambda q: rag(q)["answer"], RECORDS, show=False)
    stages = [s for s in ("retrieval", "reranking", "augmentation", "generation") if s in report]
    assert stages == ["generation"] and report["analysis"]["task_success"]["rate"] > 0.5
    assert {"retrieval", "reranking", "augmentation"} <= set(report["analysis"]["coarser"])


def test_a_context_only_system_like_an_http_service_gets_the_context_scored():
    report = evaluate_any(outside_rag("healthy", keys=("context",)), RECORDS,
                          documents=DOCUMENTS, show=False)
    assert "augmentation" in report and "retrieval" not in report
    assert report["augmentation"]["summary"]["context_recall"] == 1.0


def test_a_question_that_raises_is_a_failed_run_and_the_rest_go_on(capsys):
    rag = outside_rag("healthy")

    def flaky(question):
        if "Berlin" in question:
            raise TimeoutError("the service did not answer")
        return rag(question)

    report = evaluate_any(flaky, RECORDS, documents=DOCUMENTS)
    berlin = [r["id"] for r in RECORDS if "Berlin" in r["question"]]
    assert [e["id"] for e in report["errors"]] == berlin
    assert report["errors"][0]["error"] == "TimeoutError: the service did not answer"
    assert report["analysis"]["questions"]["failed"] >= len(berlin)
    assert f"{len(berlin)} questions raised an error in your RAG" in capsys.readouterr().out


def test_output_that_breaks_the_contract_stops_the_run_with_a_clear_message():
    with pytest.raises(ValueError, match="unknown keys \\['response'\\]"):
        evaluate_any(lambda q: {"answer": "x", "response": "y"}, RECORDS, show=False)


def test_threads_give_the_same_report_in_the_golden_order():
    rag = outside_rag("single_shot")
    one = evaluate_any(lambda q: dict(rag(q), latency_ms=1.0), RECORDS, documents=DOCUMENTS,
                       show=False)
    four = evaluate_any(lambda q: dict(rag(q), latency_ms=1.0), RECORDS, documents=DOCUMENTS,
                        workers=4, show=False)
    assert four == one


def test_a_documents_function_is_asked_only_for_the_documents_that_matter():
    asked = []

    def fetch(doc_id):
        asked.append(doc_id)
        return DOCUMENTS[doc_id]

    spans = []
    for record in RECORDS:
        if record.get("expected_evidence"):
            evidence = []
            for quote in record["expected_evidence"]:
                doc = next(name for name, text in DOCUMENTS.items() if quote in text)
                start = DOCUMENTS[doc].index(quote)
                evidence.append({"doc_id": doc, "start": start, "end": start + len(quote),
                                 "quote": quote})
            record = dict(record, expected_evidence=evidence)
        spans.append(record)
    only_berlin = [r for r in spans if "Berlin" in r["question"] and "Compare" not in
                   r["question"] and r.get("answerable", True)]
    rag, named = outside_rag("healthy", keys=("context",)), set()

    def recording(question):
        output = rag(question)
        named.update(item["doc_id"] for item in output["context"])
        return output

    report = evaluate_any(recording, only_berlin, documents=fetch, show=False)
    # fetched once each: the gold document and the documents the RAG named, nothing else
    assert sorted(asked) == sorted({"berlin.md"} | named)
    assert len(asked) < len(DOCUMENTS)
    assert report["analysis"]["task_success"]["rate"] == 1.0


def test_unchecked_golden_questions_are_used_by_default_and_refused_on_request():
    rag = outside_rag("healthy", keys=())
    report = evaluate_any(lambda q: rag(q)["answer"], RECORDS[:3], show=False)
    assert "Only 0 of 3 golden questions were checked by a person" in \
        report["analysis"]["summary"]
    with pytest.raises(ValueError, match="not reviewed yet"):
        evaluate_any(lambda q: "x", RECORDS[:3], require_validated=True, show=False)


def test_a_baseline_lists_what_got_worse():
    good = evaluate_any(outside_rag("healthy"), RECORDS, documents=DOCUMENTS, show=False)
    worse = evaluate_any(outside_rag("reverse_rerank"), RECORDS, documents=DOCUMENTS,
                         baseline=good, show=False)
    assert any(item["metric"].startswith("reranking.") for item in worse["regressions"])
