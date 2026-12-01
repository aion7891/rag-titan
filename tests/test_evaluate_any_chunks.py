"""evaluate_any() with an adapter that gives its own chunks: the chunking stage is scored."""

import pytest
from test_evaluate_any import DOCUMENTS, RECORDS, by_ids, outside_rag

from rag_titan.chunking import WordChunker
from rag_titan.evaluation import FunctionRag, evaluate_any


def own_chunks_of(fault):
    """The fault pipeline's chunks, as its own index would list them (its own ids)."""
    sources = [{"source": name, "text": text} for name, text in DOCUMENTS.items()]
    size = 7 if fault == "small_chunks" else 60
    return [{"id": c["id"], "text": c["text"], "doc_id": c["source"]}
            for c in WordChunker(chunk_size=size, overlap=0).chunk(sources)]


def adapter(fault, asked=None):
    chunks = own_chunks_of(fault)

    def chunks_of(doc_ids):
        if asked is not None:
            asked.append(list(doc_ids))
        return [chunk for chunk in chunks if chunk["doc_id"] in doc_ids]
    return FunctionRag(outside_rag(fault), chunks=chunks_of)


@pytest.mark.parametrize("fault", ["small_chunks", "healthy", "reverse_rerank"])
def test_with_its_own_chunks_the_diagnosis_includes_chunking_and_matches_the_id_path(fault):
    report, analysis = by_ids(fault)
    outside = evaluate_any(adapter(fault), RECORDS, documents=DOCUMENTS, show=False)

    assert outside["analysis"]["codes"] == analysis["codes"]
    for metric in ("recall_at_k", "precision_at_k", "mrr_at_k"):   # no passage counted twice
        assert outside["retrieval"]["summary"][metric] == \
            pytest.approx(report["retrieval"]["summary"][metric]), metric
    assert "chunking" not in outside["analysis"]["coarser"]
    assert outside["chunking"]["evidence_completeness"] == \
        pytest.approx(report["chunking"]["evidence_completeness"])


def test_tiny_chunks_are_found_as_chunking_splits():
    outside = evaluate_any(adapter("small_chunks"), RECORDS, documents=DOCUMENTS, show=False)
    assert outside["analysis"]["codes"].get("CHUNKING_SPLIT", 0) >= 20
    assert list(outside)[0] == "chunking"                    # the stages keep their order


def test_chunks_is_asked_once_and_only_for_the_gold_documents():
    asked = []
    records = [r for r in RECORDS if "Berlin" in r["question"] and "Compare" not in
               r["question"] and r.get("answerable", True)]
    evaluate_any(adapter("healthy", asked), records, documents=DOCUMENTS, show=False)
    assert asked == [["berlin.md"]]


def test_returned_passages_are_matched_to_the_systems_own_ids():
    outside = evaluate_any(adapter("healthy"), RECORDS, documents=DOCUMENTS, show=False)
    own_ids = {chunk["id"] for chunk in own_chunks_of("healthy")}
    retrieved = {row["query_id"] for row in outside["retrieval"]["per_query"]}
    assert retrieved and all(not row["missing_chunk_ids"]
                             for row in outside["retrieval"]["per_query"])
    assert outside["chunking"]["chunk_count"] == len(own_ids)


def test_chunks_without_an_id_or_text_are_refused():
    rag = FunctionRag(outside_rag("healthy"), chunks=lambda ids: [{"text": "x", "doc_id": ids[0]}])
    with pytest.raises(ValueError, match="every chunk its 'id' and 'text'"):
        evaluate_any(rag, RECORDS[:3], documents=DOCUMENTS, show=False)


def test_an_adapter_that_returns_none_keeps_the_texts_only_path():
    rag = FunctionRag(outside_rag("healthy"), chunks=lambda ids: None)
    outside = evaluate_any(rag, RECORDS, documents=DOCUMENTS, show=False)
    assert "chunking" not in outside and "chunking" in outside["analysis"]["coarser"]


def test_chunking_is_scored_on_the_gold_documents_only_whatever_the_adapter_returns():
    everything = own_chunks_of("healthy")
    rag = FunctionRag(outside_rag("healthy"), chunks=lambda ids: everything)   # ignores ids
    records = [r for r in RECORDS if "Berlin" in r["question"] and "Compare" not in
               r["question"] and r.get("answerable", True)]
    outside = evaluate_any(rag, records, documents=DOCUMENTS, show=False)

    berlin = [chunk for chunk in everything if chunk["doc_id"] == "berlin.md"]
    assert outside["chunking"]["chunk_count"] == len(berlin)
    assert outside["chunking"]["coverage"] == 1.0         # not lowered by the other offices
