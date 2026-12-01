"""
Connect any RAG system to rag-titan's evaluation.

    from rag_titan.evaluation.adapters import FunctionRag

    def my_rag(question):
        hits = my_search(question)
        return {"answer": my_llm(question, hits),
                "retrieved": [{"text": h.text, "doc_id": h.source} for h in hits]}

    rag = FunctionRag(my_rag)

Only "answer" is required. Give more when your system can, and the matching stage is
scored:

    "answer"                    the final answer text (a plain string return means this)
    "retrieved"                 what search returned, best first
    "reranked"                  the same after reranking
    "context"                   what the model was given (a list, or one string)
    "abstained"                 True when the system declined to answer
    "citations"                 the chunk ids the answer cites
    "verified_claims"           [{"text", "supported": True/False}] if you checked claims
    "task_success"              True/False when you know whether the answer was right
    "latency_ms", "retrieval_latency_ms", "generation_latency_ms", "cost_usd", "total_tokens"

Each retrieved, reranked or context item is a dict {"text", "doc_id", "id"} (give at least
"text" or "id") or just its text. Text is enough: rag-titan finds where it sits in your
documents. See items.py.
"""

from rag_titan.evaluation.adapters.items import ITEM_KEYS, check_items

# key -> (check, what it must be)
VALUES = {
    "abstained": (lambda v: isinstance(v, bool), "True or False"),
    "task_success": (lambda v: v is None or isinstance(v, bool), "True, False or None"),
    "citations": (lambda v: isinstance(v, list) and all(isinstance(i, str) for i in v),
                  "a list of chunk ids"),
    "verified_claims": (lambda v: isinstance(v, list) and all(isinstance(i, dict) for i in v),
                        'a list of {"text", "supported"} dicts'),
}
NUMBERS = ("latency_ms", "retrieval_latency_ms", "generation_latency_ms", "cost_usd",
           "total_tokens")
OUTPUT_KEYS = ("answer", *ITEM_KEYS, *VALUES, *NUMBERS)


class RagAdapter:
    """
    Connects any RAG system to rag-titan's evaluation: subclass it and write run().

    chunks() is optional. Give it when your system can list its chunks of some documents:
    the chunking stage is then scored too. It is only asked for the documents that matter.
    """

    def run(self, question):
        """Answer one question; return the answer text or a dict (see the module text)."""
        raise NotImplementedError("Write run(question) in your RagAdapter subclass")

    def chunks(self, doc_ids):
        """Return your chunks of these documents ([{"id", "text", "doc_id"}]), or None."""
        return None


class FunctionRag(RagAdapter):
    """
    A RagAdapter made from a function, the shortest way to connect a RAG system.

    Args:
        function: question -> the answer text, or a dict (see the module text).
        chunks: optional function doc_ids -> your chunks of those documents.
    """

    def __init__(self, function, chunks=None):
        if not callable(function):
            raise ValueError("FunctionRag needs a function: question -> answer or dict")
        if chunks is not None and not callable(chunks):
            raise ValueError("chunks must be a function: doc_ids -> list of chunk dicts")
        self.function = function
        self.chunk_function = chunks

    def run(self, question):
        """Call the function with the question."""
        return self.function(question)

    def chunks(self, doc_ids):
        """Call the chunks function, when one was given."""
        return self.chunk_function(doc_ids) if self.chunk_function else None


def as_adapter(rag):
    """Return rag as a RagAdapter: an adapter as it is, a function wrapped in FunctionRag."""
    if isinstance(rag, RagAdapter):
        return rag
    if callable(rag):
        return FunctionRag(rag)
    raise ValueError("Give a RagAdapter or a function question -> answer, "
                     f"got {type(rag).__name__}")


def normalize_output(output, question_id):
    """
    Return what a RAG returned for one question as a checked dict.

    Args:
        output: the answer text, or a dict with "answer" and any of OUTPUT_KEYS.
        question_id: the golden question's id, used in error messages.
    """
    where = f"Question {question_id!r}"
    if isinstance(output, str):
        return {"answer": output}
    if not isinstance(output, dict):
        raise ValueError(f"{where}: your RAG must return the answer text or a dict, "
                         f"got {type(output).__name__}")
    unknown = sorted(set(output) - set(OUTPUT_KEYS))
    if unknown:
        raise ValueError(f"{where}: unknown keys {unknown}; use {list(OUTPUT_KEYS)}")
    if not isinstance(output.get("answer"), str):
        raise ValueError(f"{where}: the dict needs 'answer' with the answer text")

    result = {"answer": output["answer"]}
    for key in ITEM_KEYS:
        if output.get(key) is not None:
            result[key] = check_items(output[key], key, question_id)
    for key, (ok, meaning) in VALUES.items():
        if key in output:
            if not ok(output[key]):
                raise ValueError(f"{where}: '{key}' must be {meaning}, got {output[key]!r}")
            result[key] = output[key]
    for key in NUMBERS:
        if output.get(key) is not None:
            result[key] = _number(output[key], key, where)
    return result


def _number(value, key, where):
    """Return a number of 0 or more, or raise a ValueError naming the key."""
    ok = isinstance(value, (int, float)) and not isinstance(value, bool) and value == value
    if not ok or value < 0:
        raise ValueError(f"{where}: '{key}' must be a number of 0 or more, got {value!r}")
    return value
