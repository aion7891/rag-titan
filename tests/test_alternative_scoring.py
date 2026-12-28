"""Alternatives through the bridges: a RAG that finds another copy of the answer is not a miss."""

from test_collect import rag_and_files  # noqa: F401  (the fixture)

from rag_titan.evaluation import collect_dataset, evaluate_any
from rag_titan.evaluation.adapters.placement import stand_in_gold
from rag_titan.evaluation.golden_evidence import other_chunk_ids

DOCS = {"hr.md": "Staff get 20 leave days every year.",
        "handbook.md": "Every employee gets 20 leave days each year.",
        "travel.md": "Leave for travel is booked in the portal."}


def span(doc_id, text=None):
    text = text or DOCS[doc_id]
    start = DOCS[doc_id].index(text)
    return {"doc_id": doc_id, "start": start, "end": start + len(text), "quote": text}


RECORD = {"id": "q1", "question": "How many leave days do staff get?",
          "expected_evidence": [span("hr.md")], "expected_answer": "20 leave days a year.",
          "required_facts": ["20 leave days"], "alternative_evidence": [span("handbook.md")],
          "related_evidence": [{"doc_id": "travel.md", "start": 0, "end": 9}]}


def finds(doc_id):
    """An outside system that retrieves one document and answers from it."""
    found = [{"text": DOCS[doc_id], "doc_id": doc_id}]
    return lambda question: {"answer": "20 leave days a year.", "retrieved": found,
                             "context": found}


def retrieval(report):
    return report["retrieval"]["per_query"][0]


def test_an_outside_system_that_finds_only_the_alternative_gets_recall_1():
    with_alternative = evaluate_any(finds("handbook.md"), [RECORD], documents=DOCS, show=False)
    plain = {k: v for k, v in RECORD.items() if k not in ("alternative_evidence",
                                                          "related_evidence")}
    without = evaluate_any(finds("handbook.md"), [plain], documents=DOCS, show=False)
    assert retrieval(with_alternative)["recall_at_k"] == 1.0
    assert retrieval(with_alternative)["hit_at_k"] == 1.0
    assert retrieval(without)["recall_at_k"] == 0.0


def test_stand_ins_give_never_returned_evidence_a_chunk():
    extra = stand_in_gold([RECORD], [], DOCS)
    assert {chunk["doc_id"] for chunk in extra} == {"hr.md", "handbook.md", "travel.md"}


def test_collect_dataset_gives_the_alternative_its_chunk_ids(rag_and_files):  # noqa: F811
    rag, files = rag_and_files
    laptop = {"doc_id": "it.md", "start": 0, "end": 11, "quote": "Remote work"}
    record = {"id": "q1", "question": "leave days", "expected_evidence": ["20 leave days"],
              "alternative_evidence": [laptop],
              "related_evidence": [{"doc_id": "it.md", "start": 12, "end": 17}]}
    [query] = collect_dataset(rag, files, [record])["queries"]
    assert query["alternative_chunk_ids"] == [["chunk_1"]]
    assert query["related_chunk_ids"] == ["chunk_1"]
    assert query["expected_chunk_ids"] == ["chunk_0"]


def test_own_chunk_labels_are_left_alone(rag_and_files):  # noqa: F811
    rag, files = rag_and_files
    outside = {"doc_id": "it.md", "start": 0, "end": 999}       # never read: not an error
    for labels in ({"expected_chunk_ids": ["chunk_0"]}, {"required_evidence_ids": ["it.md"]}):
        record = {"id": "q1", "question": "leave days", **labels,
                  "alternative_evidence": [outside]}
        [query] = collect_dataset(rag, files, [record])["queries"]
        assert "alternative_chunk_ids" not in query


def test_each_alternative_keeps_its_own_chunks_and_only_overlapping_ones():
    chunks = [{"id": f"c{n}", "doc_id": "d", "start": 10 * n, "end": 10 * n + 10}
              for n in range(4)]
    record = {"alternative_evidence": [{"doc_id": "d", "start": 12, "end": 18},
                                       {"doc_id": "d", "start": 30, "end": 40}],
              "related_evidence": [{"doc_id": "d", "start": 10, "end": 30}]}
    found = other_chunk_ids(record, chunks, {"d": "x" * 40})
    assert found == {"alternative_chunk_ids": [["c1"], ["c3"]],
                     "related_chunk_ids": ["c1", "c2"]}
