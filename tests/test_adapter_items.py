"""Tests for retrieved, reranked and context items and the chunk registry."""

import pytest

from rag_titan.evaluation.adapters import ChunkRegistry, item_id, normalize_output, run_record


def record(output, registry=None):
    registry = registry if registry is not None else ChunkRegistry()
    return run_record("q1", normalize_output(output, "q1"), registry), registry


def test_text_items_get_ids_and_become_chunks():
    run, registry = record({"answer": "x", "retrieved": ["You get 20 days.", "Remote is fine."]})
    assert run["retrieved_ids"] == [item_id("You get 20 days."), item_id("Remote is fine.")]
    assert [c["text"] for c in registry.chunk_list()] == ["You get 20 days.", "Remote is fine."]


def test_the_same_passage_gets_one_id_wherever_it_comes_back():
    run, registry = record({
        "answer": "x",
        "retrieved": [{"text": "You get 20 days.", "doc_id": "hr.md"}],
        "reranked": ["You get  20\ndays."],                      # other spacing, no doc_id
        "context": "You get 20 days.  "})
    assert run["retrieved_ids"] == run["reranked_ids"] == run["context_ids"]
    chunk = registry.chunk_list()[0]
    assert len(registry.chunk_list()) == 1
    assert chunk["doc_id"] == "hr.md" and chunk["text"] == "You get 20 days."


def test_ids_are_stable_across_questions_and_runs():
    first, registry = record({"answer": "x", "retrieved": ["Same passage."]})
    second, _ = record({"answer": "y", "context": ["Same passage."]}, registry)
    again, _ = record({"answer": "z", "retrieved": ["Same passage."]}, ChunkRegistry())
    assert first["retrieved_ids"] == second["context_ids"] == again["retrieved_ids"]
    assert item_id("Same passage.").startswith("t-") and len(item_id("Same passage.")) == 14


def test_given_ids_are_kept_and_their_text_filled_in_later():
    run, registry = record({"answer": "x", "retrieved": [{"id": "c12"}],
                            "context": [{"id": "c12", "text": "Full text.", "doc_id": "a.md"}]})
    assert run["retrieved_ids"] == run["context_ids"] == ["c12"]
    assert registry.chunk_list() == [{"id": "c12", "text": "Full text.", "doc_id": "a.md"}]


def test_an_id_with_two_different_texts_is_refused():
    with pytest.raises(ValueError, match="'c1' came back with two different texts"):
        record({"answer": "x", "retrieved": [{"id": "c1", "text": "One."}],
                "context": [{"id": "c1", "text": "Another."}]})


def test_the_first_document_of_a_passage_is_kept():
    _, registry = record({"answer": "x", "retrieved": [{"text": "Same.", "doc_id": "a.md"}],
                          "context": [{"text": "Same.", "doc_id": "b.md"}]})
    assert registry.chunk_list()[0]["doc_id"] == "a.md"


def test_the_run_record_has_the_names_build_dataset_reads():
    from rag_titan.evaluation.dataset import RUN_KEYS
    run, _ = record({"answer": "x", "retrieved": ["a"], "reranked": ["a"], "context": ["a"],
                     "abstained": False, "citations": ["c1"], "latency_ms": 5, "cost_usd": 0.1,
                     "task_success": True, "verified_claims": []})
    assert set(run) <= RUN_KEYS
    assert run["id"] == "q1" and run["answer"] == "x" and run["latency_ms"] == 5


def test_a_stage_the_system_did_not_report_is_not_in_the_record():
    run, _ = record({"answer": "x", "context": ["a"]})
    assert "retrieved_ids" not in run and "reranked_ids" not in run


def test_an_empty_list_is_a_stage_that_returned_nothing():
    run, _ = record({"answer": "x", "retrieved": []})
    assert run["retrieved_ids"] == []


@pytest.mark.parametrize("value, words", [
    ("one text", "'retrieved': must be a list"),
    ({"text": "a"}, "'retrieved': must be a list"),
    ([42], "item 1: must be a dict or a text"),
    ([{"txt": "a"}], "item 1: unknown keys ['txt']"),
    ([{"doc_id": "a.md"}], "item 1: give its 'text' or its 'id'"),
    ([{"text": "  "}], "item 1: 'text' must be a non-empty text"),
    ([{"text": "a", "id": True}], "item 1: 'id' must be a text or a whole number"),
    ([{"text": "a", "id": ""}], "item 1: 'id' must be a text or a whole number"),
    (["ok", {"text": "a", "doc_id": 3}], "item 2: 'doc_id' must be a text"),
])
def test_a_wrong_item_names_the_question_the_key_and_the_item(value, words):
    with pytest.raises(ValueError) as error:
        normalize_output({"answer": "x", "retrieved": value}, "q3")
    assert "Question 'q3', 'retrieved'" in str(error.value) and words in str(error.value)


def test_score_and_metadata_are_allowed_and_dropped():
    output = normalize_output({"answer": "x", "retrieved": [
        {"text": "a", "score": 0.9, "metadata": {"page": 2}}]}, "q1")
    assert output["retrieved"] == [{"text": "a", "id": None, "doc_id": None}]
