"""
Ranking scores when a question can be answered from more than one place.

    scores = query_ranking_scores(["c7", "c2"], query, k=5)

A golden question may have other passages that answer it too ("alternative_chunk_ids": one
list of chunk ids per alternative) and passages on its topic ("related_chunk_ids"). Each way
to the answer counts: the gold chunks, or the chunks of one alternative.

    Recall@K, Hit@K, MRR@K, AP@K   the best of the ways (finding an alternative counts)
    Precision@K                    the share of the top K that belongs to any way
    nDCG@K                         graded: gold 3, alternative 2, related 1
    gold above distractors         1.0 when a chunk that answers comes before every related
                                   chunk (a look-alike that does not answer), else 0.0

A query without these keys is scored exactly as before, by ranking_scores() alone.
"""

from rag_titan.evaluation.stages.queries import relevance_of
from rag_titan.evaluation.stages.ranking import RANKING_KEYS, gains_at_k, ndcg_at_k, ranking_scores
from rag_titan.evaluation.stages.text import average

GOLD, ALTERNATIVE, RELATED = 3, 2, 1


def answer_ways(query):
    """
    Return [[gold ids], [ids of one alternative], ...], or None for a query that has no
    alternative or related chunks (it is scored the usual way).
    """
    alternatives = query.get("alternative_chunk_ids")
    related = query.get("related_chunk_ids")
    if not alternatives and not related:
        return None
    if not isinstance(alternatives or [], list) or not all(
            isinstance(ids, list) for ids in alternatives or []):
        raise ValueError(f"Query {query['id']!r}: 'alternative_chunk_ids' must be a list of "
                         "lists of chunk ids, one list per alternative")
    if not isinstance(related or [], list):
        raise ValueError(f"Query {query['id']!r}: 'related_chunk_ids' must be a list of ids")
    gold = [cid for cid, grade in relevance_of(query).items() if grade > 0]
    return [gold, *(alternatives or [])]


def graded_relevance(query):
    """{chunk id: grade}: gold 3, alternative 2, related 1 (a chunk keeps its best grade)."""
    gold, *alternatives = answer_ways(query)
    grades = {}
    # lowest grade first, so a chunk that is also gold ends with grade 3
    for grade, ids in ((RELATED, query.get("related_chunk_ids") or []),
                       (ALTERNATIVE, [chunk_id for way in alternatives for chunk_id in way]),
                       (GOLD, gold)):
        grades.update({chunk_id: grade for chunk_id in ids})
    return grades


def useful_relevance(query):
    """{chunk id: 1} for every chunk that answers: the gold and every alternative."""
    ways = answer_ways(query)
    if ways is None:
        return relevance_of(query)
    return {chunk_id: 1 for way in ways for chunk_id in way}


def query_ranking_scores(ids, query, k):
    """
    Score one ranked list of a query, counting every way to the answer.

    Args:
        ids: chunk ids, best first.
        query: the query with its gold labels.
        k: how many results to score.
    """
    ways = answer_ways(query)
    if ways is None:
        return ranking_scores(ids, relevance_of(query), k)
    ways = [way for way in ways if way]
    if not ways:
        return {key: None for key in RANKING_KEYS}
    each = [ranking_scores(ids, {chunk_id: 1 for chunk_id in way}, k) for way in ways]
    found = sum(gain > 0 for gain in gains_at_k(ids, useful_relevance(query), k))
    precision, recall = found / k, max(scores["recall_at_k"] for scores in each)
    return {
        "precision_at_k": precision,
        "recall_at_k": recall,
        "f1_at_k": 2 * precision * recall / (precision + recall) if found else 0.0,
        "hit_at_k": max(scores["hit_at_k"] for scores in each),
        "mrr_at_k": max(scores["mrr_at_k"] for scores in each),
        "ndcg_at_k": ndcg_at_k(ids, graded_relevance(query), k),
        "average_precision_at_k": max(scores["average_precision_at_k"] for scores in each),
    }


def distractor_ids(query):
    """The related chunks that do not also answer: the look-alikes of the query, in order."""
    useful = useful_relevance(query) if answer_ways(query) is not None else {}
    return [chunk_id for chunk_id in query.get("related_chunk_ids") or []
            if chunk_id not in useful]


def gold_above_distractors(ids, query):
    """
    1.0 when a chunk that answers ranks above every distractor in ids, 0.0 when one does not,
    None for a query without distractors.

    The whole list counts, not only the top K: a distractor that was not retrieved is below
    the gold, and a list without any answering chunk is 0.0.

    Args:
        ids: chunk ids, best first.
        query: the query with its gold labels and "related_chunk_ids".
    """
    distractors = set(distractor_ids(query))
    if not distractors:
        return None
    useful = useful_relevance(query)
    for chunk_id in ids:
        if chunk_id in useful:
            return 1.0
        if chunk_id in distractors:
            return 0.0
    return 0.0


def add_distractor_score(summary, per_query):
    """
    Add "gold_above_distractors" (the mean over the queries that have distractors) to the
    summary, only when some query has them, so other reports stay as they were.

    Args:
        summary: the stage summary, changed in place.
        per_query: the per-query scores.
    """
    values = [scores["gold_above_distractors"] for scores in per_query
              if "gold_above_distractors" in scores]
    if values:
        summary["gold_above_distractors"] = average(values)
