"""
Analysis of an evaluation: error ranges, failure causes, slices and the weakness map.

    from rag_titan.evaluation.analysis import wilson_interval, mcnemar

This package only reads reports and golden metadata: it never changes a score.
"""

from rag_titan.evaluation.analysis.intervals import bootstrap_interval, wilson_interval
from rag_titan.evaluation.analysis.paired import mcnemar, paired_bootstrap

__all__ = ["bootstrap_interval", "mcnemar", "paired_bootstrap", "wilson_interval"]
