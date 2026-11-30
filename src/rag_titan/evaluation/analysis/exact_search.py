"""
Exact vector search, to tell a weak embedding model from a weak retriever.

    top = exact_top_ids(data["embeddings"], k=5)      # {query_id: {chunk ids}}

When the right chunk was not retrieved, one question decides who is to blame: would
a perfect search over these vectors have found it? If not, the embeddings put the
question and its evidence far apart (EMBEDDING_MISS). If yes, the retriever lost it
(RETRIEVAL_MISS). The search is brute force: one cosine per chunk and question.
"""

from rag_titan.evaluation.stages.queries import check_k
from rag_titan.evaluation.stages.text import cosine


def exact_top_ids(embeddings, k):
    """
    Return {query_id: set of the k chunk ids nearest to the question}, by exact cosine.

    Args:
        embeddings: the "embeddings" input of RAGEvaluator ({"vectors": {chunk_id: vector},
            "query_vectors": {query_id: vector}}), or None.
        k: how many neighbours to keep.

    Returns:
        A dict; empty when there are no vectors, so nothing is claimed about embeddings.
    """
    check_k(k)
    if not isinstance(embeddings, dict):
        return {}
    vectors = embeddings.get("vectors") or {}
    queries = embeddings.get("query_vectors") or {}
    return {query_id: _nearest(vector, vectors, k) for query_id, vector in queries.items()}


def _nearest(query_vector, vectors, k):
    """Return the ids of the k chunk vectors with the highest cosine to the question."""
    scored = [(chunk_id, cosine(query_vector, vector)) for chunk_id, vector in vectors.items()]
    scored = [(chunk_id, score) for chunk_id, score in scored if score is not None]
    scored.sort(key=lambda pair: pair[1], reverse=True)
    return {chunk_id for chunk_id, _ in scored[:k]}
