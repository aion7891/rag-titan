"""Tests for RagAdapter, FunctionRag and checking what a RAG system returns."""

import pytest

from rag_titan.evaluation.adapters import (
    OUTPUT_KEYS,
    FunctionRag,
    RagAdapter,
    as_adapter,
    normalize_output,
)


def test_a_plain_string_is_the_answer():
    assert normalize_output("20 days", "q1") == {"answer": "20 days"}


def test_answer_only_and_the_full_set_are_accepted():
    assert normalize_output({"answer": "x"}, "q1") == {"answer": "x"}
    full = normalize_output({
        "answer": "20 days", "retrieved": [{"id": "c1", "text": "You get 20 days"}],
        "reranked": ["You get 20 days"], "context": "You get 20 days", "abstained": False,
        "citations": ["c1"], "verified_claims": [{"text": "20 days", "supported": True}],
        "task_success": True, "latency_ms": 840, "retrieval_latency_ms": 60.5,
        "generation_latency_ms": 700, "cost_usd": 0.0004, "total_tokens": 910}, "q1")
    assert set(full) == set(OUTPUT_KEYS)
    assert full["context"] == [{"text": "You get 20 days", "id": None, "doc_id": None}]


def test_none_values_are_left_out_as_if_not_given():
    assert normalize_output({"answer": "x", "retrieved": None, "latency_ms": None}, "q1") == \
        {"answer": "x"}


# the four illustration adapters of the docs: each must give a usable output
def test_a_langchain_style_output_is_accepted():
    docs = [{"page_content": "You get 20 days.", "metadata": {"source": "hr.md"}}]
    output = {"answer": "20 days",
              "retrieved": [{"text": d["page_content"], "doc_id": d["metadata"]["source"]}
                            for d in docs],
              "context": [{"text": d["page_content"], "doc_id": d["metadata"]["source"]}
                          for d in docs]}
    assert normalize_output(output, "q1")["retrieved"][0]["doc_id"] == "hr.md"


def test_a_llamaindex_style_output_with_ids_and_scores_is_accepted():
    nodes = [{"id": "node-7", "text": "You get 20 days.", "doc_id": "hr.md", "score": 0.82}]
    output = normalize_output({"answer": "20 days", "retrieved": nodes, "context": nodes}, "q1")
    assert output["retrieved"][0] == {"text": "You get 20 days.", "id": "node-7",
                                      "doc_id": "hr.md"}


def test_an_http_service_that_returns_only_sources_is_accepted():
    reply = {"answer": "20 days", "sources": [{"text": "You get 20 days.", "source": "hr.md"}]}
    output = {"answer": reply["answer"],
              "context": [{"text": s["text"], "doc_id": s["source"]} for s in reply["sources"]]}
    assert list(normalize_output(output, "q1")) == ["answer", "context"]


def test_a_logged_run_with_integer_ids_is_accepted():
    output = normalize_output({"answer": "x", "retrieved": [{"id": 12}, {"id": 40}]}, "q1")
    assert [item["id"] for item in output["retrieved"]] == ["12", "40"]


@pytest.mark.parametrize("output, words", [
    (42, "the answer text or a dict"),
    (["20 days"], "the answer text or a dict"),
    ({"retrieved": []}, "needs 'answer'"),
    ({"answer": None}, "needs 'answer'"),
    ({"answer": "x", "response": "y"}, "unknown keys ['response']"),
    ({"answer": "x", "docs": []}, "unknown keys ['docs']"),
    ({"answer": "x", "abstained": "no"}, "'abstained' must be True or False"),
    ({"answer": "x", "task_success": 1}, "'task_success' must be True, False or None"),
    ({"answer": "x", "citations": "c1"}, "'citations' must be a list of chunk ids"),
    ({"answer": "x", "citations": [1]}, "'citations' must be a list of chunk ids"),
    ({"answer": "x", "verified_claims": ["ok"]}, "'verified_claims' must be a list"),
    ({"answer": "x", "latency_ms": -1}, "'latency_ms' must be a number of 0 or more"),
    ({"answer": "x", "cost_usd": True}, "'cost_usd' must be a number of 0 or more"),
    ({"answer": "x", "total_tokens": float("nan")}, "'total_tokens' must be a number"),
])
def test_a_wrong_output_names_the_question_and_the_problem(output, words):
    with pytest.raises(ValueError) as error:
        normalize_output(output, "q7")
    assert "Question 'q7'" in str(error.value) and words in str(error.value)


def test_unknown_keys_error_lists_the_names_to_use():
    with pytest.raises(ValueError, match="use \\['answer', 'retrieved'"):
        normalize_output({"answer": "x", "result": 1}, "q1")


# ---- adapters ----

def test_function_rag_calls_the_function_and_the_optional_chunks_function():
    rag = FunctionRag(lambda question: f"answer to {question}",
                      chunks=lambda doc_ids: [{"id": "c1", "text": "t", "doc_id": doc_ids[0]}])
    assert rag.run("leave?") == "answer to leave?"
    assert rag.chunks(["hr.md"]) == [{"id": "c1", "text": "t", "doc_id": "hr.md"}]
    assert FunctionRag(lambda q: q).chunks(["hr.md"]) is None


def test_function_rag_refuses_what_is_not_a_function():
    with pytest.raises(ValueError, match="needs a function"):
        FunctionRag("my_rag")
    with pytest.raises(ValueError, match="chunks must be a function"):
        FunctionRag(lambda q: q, chunks=[])


def test_a_subclass_only_needs_run():
    class MyRag(RagAdapter):
        def run(self, question):
            return {"answer": question.upper()}

    rag = MyRag()
    assert rag.run("hi") == {"answer": "HI"} and rag.chunks(["a"]) is None
    with pytest.raises(NotImplementedError, match="Write run"):
        RagAdapter().run("hi")


def test_as_adapter_accepts_adapters_and_functions_only():
    adapter = FunctionRag(lambda q: q)
    assert as_adapter(adapter) is adapter
    assert as_adapter(lambda q: q).run("x") == "x"
    with pytest.raises(ValueError, match="Give a RagAdapter or a function"):
        as_adapter("not a rag")
