"""
A keyword index of the passages, for the checks that search the corpus.

    index = PassageIndex(passages)
    index.search("meal allowance", top_k=20)    # the best passages, best first
    index.gold(record)                           # numbers of the passages that hold its evidence
"""

from rag_titan.retrieval.bm25 import BM25Index


class PassageIndex:
    """BM25 over the passages (rag-titan's own BM25: no model, no dependency)."""

    def __init__(self, passages):
        if not passages:
            raise ValueError("PassageIndex needs at least one passage")
        self.passages = list(passages)
        self.bm25 = BM25Index([passage["text"] for passage in self.passages])

    def search(self, query, top_k=20):
        """Return up to top_k (passage, score) pairs, best first."""
        return [(self.passages[number], score) for number, score in self.bm25.search(query, top_k)]

    def scores(self, query):
        """Return {passage number: BM25 score} for every passage sharing a word with the query."""
        return self.bm25.scores(query)

    def gold(self, record):
        """Return the numbers of the passages that overlap the record's evidence spans."""
        spans = record.get("expected_evidence") or []
        return {number for number, passage in enumerate(self.passages)
                for span in spans if isinstance(span, dict)
                and passage["doc_id"] == span["doc_id"]
                and passage["start"] < span["end"] and passage["end"] > span["start"]}
