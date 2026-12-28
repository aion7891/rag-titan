"""
Runtime for the parts of the evaluation that call a model (generating golden questions).

    from rag_titan.evaluation.runtime import CachedLLM, ask_json

CachedLLM remembers every reply and limits real calls; ask_json() gets checked JSON out of any
reply. Nothing here is needed to evaluate a RAG: only to write golden questions with a model.
"""

from rag_titan.evaluation.runtime.cached_llm import (
    BudgetExhausted,
    CachedLLM,
    ModelUnavailable,
    cache_key,
)
from rag_titan.evaluation.runtime.json_reply import (
    ModelReplyError,
    ask_json,
    check_reply,
    parse_json_reply,
    strip_thinking,
)

__all__ = ["BudgetExhausted", "CachedLLM", "ModelReplyError", "ModelUnavailable", "ask_json",
           "cache_key", "check_reply", "parse_json_reply", "strip_thinking"]
