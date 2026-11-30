"""
Ask every golden question to a RAG and record what each stage produced.

    asked = run_golden(FunctionRag(my_rag), "golden.json", workers=4)
    asked["runs"]        # one run record per question, in the golden order
    asked["errors"]      # [{"id", "error"}] of the questions where your RAG raised

A question where your RAG raises (a timeout, a server error) is recorded as a failed run with
the error, and the others go on. Output that does not follow the adapter contract is a bug in
the adapter: it stops the run with a message that says what is wrong.
"""

import time
from concurrent.futures import ThreadPoolExecutor

from rag_titan.evaluation.adapters.base import as_adapter, normalize_output
from rag_titan.evaluation.adapters.items import ChunkRegistry, run_record
from rag_titan.evaluation.golden import load_golden


def run_golden(rag, golden, workers=1):
    """
    Return {"runs", "registry", "errors", "golden"} for every golden question.

    Args:
        rag: a RagAdapter, or a function question -> answer text or dict.
        golden: path to a golden set, or a list of golden questions.
        workers: how many questions are asked at the same time (threads); a slow model or
            service gains the most. The results keep the golden order.
    """
    adapter = as_adapter(rag)
    golden = load_golden(golden)
    if not isinstance(workers, int) or isinstance(workers, bool) or workers < 1:
        raise ValueError(f"workers must be a whole number of at least 1, got {workers!r}")

    def ask(record):
        return _ask(adapter, record)

    if workers == 1:
        answers = [ask(record) for record in golden]
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            answers = list(pool.map(ask, golden))

    registry, runs, errors = ChunkRegistry(), [], []
    for record, (output, error) in zip(golden, answers):
        if error:
            errors.append({"id": record["id"], "error": error})
            runs.append({"id": record["id"], "answer": "", "task_success": False})
        else:
            runs.append(run_record(record["id"], normalize_output(output, record["id"]),
                                   registry))
    return {"runs": runs, "registry": registry, "errors": errors, "golden": golden}


def _ask(adapter, record):
    """Return (output with its latency, None), or (None, the error) when the RAG raised."""
    started = time.perf_counter()
    try:
        output = adapter.run(record["question"])
    except Exception as error:    # the system under test failed on this question
        return None, f"{type(error).__name__}: {error}"
    if isinstance(output, str):
        output = {"answer": output}
    timed = getattr(adapter, "measures_time", True)     # logs keep only what they recorded
    if timed and isinstance(output, dict) and output.get("latency_ms") is None:
        output = {**output, "latency_ms": (time.perf_counter() - started) * 1000}
    return output, None
