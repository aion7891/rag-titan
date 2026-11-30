"""
Adapters: evaluate any RAG system, whatever it is built with.

    from rag_titan.evaluation.adapters import FunctionRag, RagAdapter

A RagAdapter answers one question and reports what each stage produced. A function that
does that is enough: FunctionRag(my_function).
"""

from rag_titan.evaluation.adapters.base import (
    OUTPUT_KEYS,
    FunctionRag,
    RagAdapter,
    as_adapter,
    normalize_output,
)
from rag_titan.evaluation.adapters.documents import DocumentSource
from rag_titan.evaluation.adapters.evaluate import evaluate_any
from rag_titan.evaluation.adapters.items import ChunkRegistry, item_id, run_record
from rag_titan.evaluation.adapters.logs import LoggedRag, evaluate_logs, runs_from_jsonl
from rag_titan.evaluation.adapters.run import run_golden

__all__ = ["OUTPUT_KEYS", "ChunkRegistry", "DocumentSource", "FunctionRag", "LoggedRag",
           "RagAdapter", "as_adapter", "evaluate_any", "evaluate_logs", "item_id",
           "normalize_output", "run_golden", "run_record", "runs_from_jsonl"]
