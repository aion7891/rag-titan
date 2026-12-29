"""
The golden judge: checks the quality of golden records (never your RAG's answers).

    from rag_titan.evaluation.judge import code_checks
    result = code_checks(record, documents, brief)    # what code decides, with no model

Layer 1 is code (rules.py, with claims.py and numbers.py): it decides what it can be sure of
and leaves the rest "open" for the judges.
"""

from rag_titan.evaluation.judge.claims import copied, split_claims
from rag_titan.evaluation.judge.numbers import compare_numbers, numbers_of
from rag_titan.evaluation.judge.rules import CHECKS, code_checks

__all__ = ["CHECKS", "code_checks", "compare_numbers", "copied", "numbers_of", "split_claims"]
