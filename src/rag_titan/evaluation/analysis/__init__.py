"""
Analysis of an evaluation: error ranges, failure causes, the funnel, slices and the weakness map.

    from rag_titan.evaluation.analysis import analyze

    report["analysis"] = analyze(report, data, golden="golden.json")

Smaller parts, for people who want one thing only:
    from rag_titan.evaluation.analysis import attribute_failures, build_funnel, wilson_interval

This package only reads reports and golden metadata: it never changes a score.
"""

from rag_titan.evaluation.analysis.analyzer import analyze
from rag_titan.evaluation.analysis.attribution import CODE_STAGES, attribute_failures
from rag_titan.evaluation.analysis.compare import compare_reports
from rag_titan.evaluation.analysis.funnel import build_funnel
from rag_titan.evaluation.analysis.intervals import bootstrap_interval, wilson_interval
from rag_titan.evaluation.analysis.paired import mcnemar, paired_bootstrap

__all__ = ["CODE_STAGES", "analyze", "attribute_failures", "bootstrap_interval", "build_funnel",
           "compare_reports", "mcnemar", "paired_bootstrap", "wilson_interval"]
