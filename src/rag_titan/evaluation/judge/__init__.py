"""
The golden judge: checks the quality of golden records (never your RAG's answers).

    from rag_titan.evaluation.judge import judge_golden
    result = judge_golden("golden.json", files=["docs/"], judge=a, reviewer=b)

Layer 1 is code (rules.py, with claims.py and numbers.py): it decides what it can be sure of
and leaves the rest "open". Then two blind judges and an adjudicator (panel.py); run.py judges
a whole set, check.py proves with no model that the verdicts are up to date.
"""

from rag_titan.evaluation.judge.check import check_verdicts
from rag_titan.evaluation.judge.claims import copied, split_claims
from rag_titan.evaluation.judge.numbers import compare_numbers, numbers_of
from rag_titan.evaluation.judge.rules import CHECKS, code_checks
from rag_titan.evaluation.judge.run import judge_golden

__all__ = ["CHECKS", "check_verdicts", "code_checks", "compare_numbers", "copied",
           "judge_golden", "numbers_of", "split_claims"]
