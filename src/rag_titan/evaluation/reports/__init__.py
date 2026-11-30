"""Reports: save evaluation reports as JSON or Markdown and compare them over time."""

from rag_titan.evaluation.reports.compare import find_regressions, flatten, trends
from rag_titan.evaluation.reports.failures import failed_queries
from rag_titan.evaluation.reports.manager import ReportManager
from rag_titan.evaluation.reports.markdown import to_markdown
from rag_titan.evaluation.reports.noise import compare_with_baseline, regressions_beyond_noise
from rag_titan.evaluation.reports.run import evaluate_file, summary_text

__all__ = [
    "ReportManager",
    "compare_with_baseline",
    "evaluate_file",
    "failed_queries",
    "find_regressions",
    "flatten",
    "regressions_beyond_noise",
    "summary_text",
    "to_markdown",
    "trends",
]
