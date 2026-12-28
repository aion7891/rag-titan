"""
What one generation run shares: the cached models, the passage index, facts per passage, waves.

    context = make_context(llm, verifier, passages, ".rag_titan_eval", max_calls=500)
    stopped = waves(items, work, workers=4, still_wanted=..., keep=...)
"""

import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from rag_titan.evaluation.generate.facts import extract_facts
from rag_titan.evaluation.generate.prompts import VERSIONS as GENERATE_PROMPTS
from rag_titan.evaluation.runtime import (
    BudgetExhausted,
    CachedLLM,
    ModelReplyError,
    ModelUnavailable,
)
from rag_titan.evaluation.verify.confidence import ACCEPT_AT, REVIEW_AT
from rag_titan.evaluation.verify.index import PassageIndex
from rag_titan.evaluation.verify.prompts import VERSIONS as VERIFY_PROMPTS


def make_context(llm, verifier, passages, workspace, max_calls, keep_parametric):
    """The shared parts of a run; both models cache in workspace/cache.sqlite."""
    cache = Path(workspace) / "cache.sqlite"
    cache.parent.mkdir(parents=True, exist_ok=True)
    verifier = verifier or llm
    generator = CachedLLM(llm, cache, max_calls)
    checker = generator if verifier is llm else CachedLLM(verifier, cache, max_calls)
    context = {"generator": generator, "verifier": checker, "index": PassageIndex(passages),
               "same_model": verifier is llm or verifier.model == llm.model,
               "keep_parametric": keep_parametric, "accept_at": ACCEPT_AT,
               "review_at": REVIEW_AT,
               "provenance": {"generator": llm.model, "verifier": verifier.model,
                              "prompts": {**GENERATE_PROMPTS, **VERIFY_PROMPTS}}}
    context["facts"] = _facts_cache(generator)
    context["used"] = set()          # evidence spans of written questions: not asked again
    context["questions"] = set()     # their wording, to drop a duplicate
    return context


def _facts_cache(generator):
    """facts(passage): Step A once per passage, shared by the questions written from it."""
    found, lock = {}, threading.Lock()

    def facts(passage):
        with lock:
            if passage["id"] in found:
                return found[passage["id"]]
        try:
            kept, _ = extract_facts(generator, passage)
        except ModelReplyError:
            kept = []
        with lock:
            found[passage["id"]] = kept
        return kept
    return facts


def model_calls(context):
    """{model name: {"calls", "cached"}} of the run."""
    models = {context["generator"].model: context["generator"]}
    models[context["verifier"].model] = context["verifier"]
    return {name: model.stats() for name, model in models.items()}


def waves(items, work, workers, still_wanted, keep):
    """
    Run `work` on the items `workers` at a time, in order, while still_wanted(item) says so.

    Returns None, or why the run stopped (the call limit, or a model that could not answer).
    Results are kept in item order, so the same seed, cache and number of workers give the same
    result. More workers can give a slightly different set: questions in one wave are written
    before they know each other.
    """
    position = 0
    while position < len(items):
        wave = []
        while position < len(items) and len(wave) < workers:
            if still_wanted(items[position]):
                wave.append(items[position])
            position += 1
        if not wave:
            continue
        try:
            results = _map(work, wave, workers)
        except BudgetExhausted as error:
            return str(error)
        except ModelUnavailable as error:
            return stop_reason(error)
        for result in results:
            keep(result)
    return None


def stop_reason(error):
    """Why a run stopped on a failed model call, and how to go on."""
    return f"{error}. Rerun the same command to resume: the finished replies are cached"


def _map(work, wave, workers):
    """Run the work on one wave: in threads when workers > 1."""
    if workers == 1:
        return [work(item) for item in wave]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(work, wave))
