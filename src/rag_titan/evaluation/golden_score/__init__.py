"""
Is a golden set good enough to trust a score made with it? Told by code, with no model.

    from rag_titan.evaluation.golden_score import golden_score
    report = golden_score("golden.json", documents=texts, brief=brief, weights="V=2")
    report["score"], report["parts"], report["readiness"], report["warnings"]

parts.py and risks.py compute the five parts, readiness.py the stage readiness,
set_warnings.py the near duplicates and the type balance, score.py puts them together.
"""

from rag_titan.evaluation.golden_score.readiness import stage_readiness
from rag_titan.evaluation.golden_score.score import PARTS, golden_score, parse_weights

__all__ = ["PARTS", "golden_score", "parse_weights", "stage_readiness"]
