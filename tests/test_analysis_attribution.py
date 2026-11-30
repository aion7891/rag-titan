"""Tests for per-question failure codes: one test for each code, then the order of the checks."""


from rag_titan.evaluation import RAGEvaluator
from rag_titan.evaluation.analysis.attribution import CODE_STAGES, attribute_failures

TEXT = "Intro text here. Flights above 500 euros need approval 14 days before travel. The end."
QUOTE = "Flights above 500 euros need approval 14 days before travel."


def query(**extra):
    """A question whose pipeline did everything right, with the given changes."""
    base = {"id": "q1", "text": "How early is approval needed?", "answerable": True,
            "expected_chunk_ids": ["c1"], "retrieved_ids": ["c1", "c9"],
            "reranked_ids": ["c1"], "context_ids": ["c1"],
            "answer": "14 days before travel.", "expected_answer": "14 days before travel.",
            "required_facts": ["14"]}
    base.update(extra)
    return base


def run(queries, k=3, **data):
    """Evaluate the queries and attribute their failures; return {id: record}."""
    queries = queries if isinstance(queries, list) else [queries]
    data = dict(data, queries=queries)
    report = RAGEvaluator(k=k).evaluate(**data)
    return {record["id"]: record for record in attribute_failures(report, data, k=k)}


def code_of(queries, **data):
    """The failure code of the first question."""
    return next(iter(run(queries, **data).values()))["code"]


def test_a_correct_question_has_no_code():
    record = run(query())["q1"]
    assert record["code"] is None and record["evidence_lost"] is None
    assert record["outcome"] is True


def test_chunking_split_when_a_boundary_cuts_the_evidence():
    start = TEXT.index(QUOTE)
    cut = start + 20
    chunks = [{"id": "c1", "text": TEXT[:cut], "start": 0, "end": cut},
              {"id": "c2", "text": TEXT[cut:], "start": cut, "end": len(TEXT)}]
    wrong = query(expected_evidence=[QUOTE], expected_chunk_ids=["c1", "c2"],
                  retrieved_ids=["c1", "c2"], reranked_ids=["c1", "c2"],
                  context_ids=["c1", "c2"], answer="30 days")
    assert code_of(wrong, chunks=chunks, document_text=TEXT) == "CHUNKING_SPLIT"


def test_embedding_miss_when_even_exact_search_does_not_find_the_evidence():
    vectors = {"c1": [1.0, 0.0], "c2": [0.0, 1.0], "c3": [0.0, 0.9]}
    embeddings = {"vectors": vectors, "query_vectors": {"q1": [0.0, 1.0]}}
    missed = query(retrieved_ids=["c2"], reranked_ids=["c2"], context_ids=["c2"],
                   answer="30 days")
    assert code_of(missed, embeddings=embeddings, k=1) == "EMBEDDING_MISS"


def test_retrieval_miss_when_exact_search_would_have_found_it():
    vectors = {"c1": [1.0, 0.0], "c2": [0.0, 1.0]}
    embeddings = {"vectors": vectors, "query_vectors": {"q1": [1.0, 0.0]}}
    missed = query(retrieved_ids=["c2"], answer="30 days")
    assert code_of(missed, embeddings=embeddings, k=1) == "RETRIEVAL_MISS"


def test_retrieval_miss_without_vectors_is_never_called_an_embedding_miss():
    assert code_of(query(retrieved_ids=["c9", "c8"], answer="30 days")) == "RETRIEVAL_MISS"


def test_evidence_found_below_rank_k_counts_as_not_retrieved():
    deep = query(retrieved_ids=["c9", "c8", "c7", "c1"], answer="30 days")
    assert code_of(deep, k=3) == "RETRIEVAL_MISS"
    assert code_of(deep, k=4) == "WRONG_ANSWER"


def test_retrieval_partial_when_only_some_of_the_needed_evidence_is_found():
    two = query(expected_chunk_ids=["c1", "c2"], retrieved_ids=["c1", "c9"], answer="30 days")
    assert code_of(two) == "RETRIEVAL_PARTIAL"


def test_one_needed_chunk_missing_is_a_miss_not_a_partial():
    assert code_of(query(retrieved_ids=["c9"], answer="30 days")) == "RETRIEVAL_MISS"


def test_rerank_drop_when_the_reranker_pushes_the_evidence_out():
    dropped = query(retrieved_ids=["c1", "c2"], reranked_ids=["c2"], answer="30 days")
    assert code_of(dropped) == "RERANK_DROP"


def test_context_drop_when_the_evidence_is_not_packed():
    dropped = query(reranked_ids=["c1", "c2"], context_ids=["c2"], answer="30 days")
    assert code_of(dropped) == "CONTEXT_DROP"


def test_over_refusal_when_the_evidence_was_there_and_the_system_declined():
    refused = query(answer="I could not find that.", abstained=True)
    assert code_of(refused) == "OVER_REFUSAL"


def test_hallucination_when_a_claim_is_not_supported():
    claims = [{"text": "Approval takes 90 days.", "supported": False}]
    assert code_of(query(answer="90 days", verified_claims=claims)) == "HALLUCINATION"


def test_incomplete_when_a_required_fact_is_missing():
    incomplete = query(required_facts=["14", "manager"], answer="14 days before travel.")
    assert code_of(incomplete) == "INCOMPLETE"


def test_wrong_answer_when_the_evidence_was_there_and_the_answer_is_wrong():
    assert code_of(query(answer="30 days")) == "WRONG_ANSWER"


def test_false_answer_when_a_question_that_cannot_be_answered_was_answered():
    trick = query(answerable=False, expected_chunk_ids=[], abstained=False)
    assert code_of(trick) == "FALSE_ANSWER"


def test_a_question_that_cannot_be_answered_and_was_declined_passes():
    trick = query(answerable=False, expected_chunk_ids=[], abstained=True)
    record = run(trick)["q1"]
    assert record["code"] is None and record["outcome"] is True and record["skipped"] == []


def test_every_code_is_covered_by_a_test_and_has_a_stage():
    assert len(CODE_STAGES) == 11
    assert set(CODE_STAGES.values()) == {"chunking", "embedding", "retrieval", "reranking",
                                         "augmentation", "generation"}


# ---- order of the checks, missing stages, and right answers with lost evidence ----

def test_the_earliest_failing_stage_wins():
    broken = query(retrieved_ids=["c9"], reranked_ids=["c9"], context_ids=["c9"],
                   answer="30 days")
    assert code_of(broken) == "RETRIEVAL_MISS"          # not RERANK_DROP or CONTEXT_DROP


def test_stages_without_data_are_skipped_and_listed_never_guessed():
    bare = {"id": "q1", "text": "?", "answer": "30 days", "expected_answer": "14 days",
            "required_facts": ["14"], "answerable": True}
    record = run(bare)["q1"]
    assert record["code"] == "WRONG_ANSWER"
    assert record["skipped"] == ["chunking", "retrieval", "reranking", "augmentation"]


def test_a_missing_reranker_list_does_not_blame_the_reranker():
    no_rerank = query(answer="30 days")
    del no_rerank["reranked_ids"]
    record = run(no_rerank)["q1"]
    assert record["code"] == "WRONG_ANSWER" and record["skipped"] == ["chunking", "reranking"]


def test_a_right_answer_with_lost_evidence_is_not_a_failure_but_is_remembered():
    lucky = query(retrieved_ids=["c9"], reranked_ids=["c9"], context_ids=["c9"])
    record = run(lucky)["q1"]
    assert record["code"] is None and record["evidence_lost"] == "RETRIEVAL_MISS"


def test_without_answers_the_evidence_loss_is_the_failure():
    retrieval_only = {"id": "q1", "text": "?", "expected_chunk_ids": ["c1"],
                      "retrieved_ids": ["c9"]}
    record = run(retrieval_only)["q1"]
    assert record["outcome"] is None and record["code"] == "RETRIEVAL_MISS"


def test_task_success_label_decides_over_word_matching():
    right_in_other_words = query(answer="two weeks", task_success=True)
    wrong_in_same_words = query(task_success=False)
    assert run(right_in_other_words)["q1"]["code"] is None
    assert run(right_in_other_words)["q1"]["basis"] == "task_success"
    assert code_of(wrong_in_same_words) == "WRONG_ANSWER"


# ---- where the gold groups come from ----

def test_graded_relevance_needs_only_the_best_graded_chunks():
    graded = query(relevance={"c1": 3, "c2": 1}, retrieved_ids=["c1"], answer="30 days")
    del graded["expected_chunk_ids"]
    assert code_of(graded) == "WRONG_ANSWER"           # c2 (grade 1) is not needed

    only_related = dict(graded, retrieved_ids=["c2"], reranked_ids=["c2"], context_ids=["c2"])
    assert code_of(only_related) == "RETRIEVAL_MISS"


def test_file_labels_need_one_chunk_of_each_file():
    chunks = [{"id": "a1", "text": "A one", "doc_id": "a.md"},
              {"id": "a2", "text": "A two", "doc_id": "a.md"},
              {"id": "b1", "text": "B one", "doc_id": "b.md"}]
    docs = {"a.md": "A one A two", "b.md": "B one"}
    wanted = {"id": "q1", "text": "?", "required_evidence_ids": ["a.md", "b.md"],
              "expected_chunk_ids": ["a1", "a2", "b1"], "retrieved_ids": ["a1", "b1"]}
    assert run(wanted, chunks=chunks, documents=docs)["q1"]["evidence_lost"] is None

    only_a = dict(wanted, retrieved_ids=["a1", "a2"])
    assert run(only_a, chunks=chunks, documents=docs)["q1"]["evidence_lost"] == "RETRIEVAL_PARTIAL"
