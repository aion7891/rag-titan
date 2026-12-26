"""
Verify generated golden questions with a second model, and decide with a confidence.

    from rag_titan.evaluation.verify import verify_question
"""

from rag_titan.evaluation.verify.answers import closed_book, compare, round_trip
from rag_titan.evaluation.verify.cascade import verify_question
from rag_titan.evaluation.verify.confidence import confidence, decide, round_trip_factor
from rag_titan.evaluation.verify.index import PassageIndex

__all__ = ["PassageIndex", "closed_book", "compare", "confidence", "decide", "round_trip",
           "round_trip_factor", "verify_question"]
