"""
generate_golden(): write a golden set for your documents with a model, every label checked.

    from rag_titan.evaluation.generate import generate_golden
    from rag_titan.llm import OllamaLLM

    result = generate_golden(files=["docs/"], size=50, llm=OllamaLLM("gemma3:4b"),
                             verifier=OllamaLLM("qwen3:4b"))
    print(result["summary"])

Plan the seeds, extract facts once per passage (Step A), write and verify questions in waves
until each type has enough accepted ones (Step B and the cascade), then make the unanswerable
questions from accepted ones. Every reply is cached in workspace/cache.sqlite: a rerun, or a run
that was stopped, costs nothing for what was already asked.
"""

import random

from rag_titan.evaluation.adapters.documents import DocumentSource
from rag_titan.evaluation.brief import apply_brief, load_brief
from rag_titan.evaluation.brief_match import brief_quality, settle_brief
from rag_titan.evaluation.generate.candidates import answerable_candidate, linked_candidate
from rag_titan.evaluation.generate.fingerprints import document_fingerprints
from rag_titan.evaluation.generate.outputs import free_path, quality_of, summary_text, write_outputs
from rag_titan.evaluation.generate.passages import split_passages
from rag_titan.evaluation.generate.plan import make_plan
from rag_titan.evaluation.generate.rebalance import harden_easy, top_up_rounds
from rag_titan.evaluation.generate.rewrites import rewrite_stage
from rag_titan.evaluation.generate.run_context import make_context, model_calls, waves
from rag_titan.evaluation.generate.styles import STYLE_MIX, style_counts
from rag_titan.evaluation.generate.unanswerable_stage import unanswerable_waves
from rag_titan.evaluation.golden_sizes import with_size
from rag_titan.evaluation.stages.text import tokenize


def generate_golden(files=None, documents=None, size=50, llm=None, verifier=None,
                    output="golden.json", workspace=".rag_titan_eval", seed=0, mix=None,
                    styles=STYLE_MIX, workers=1, max_calls=None, keep_parametric=False,
                    include_review=False, show=True, brief=None):
    """
    Write a golden question set for the documents; return {"questions", "review", "quality",
    "summary", "path"}.

    Args:
        files: file or folder paths of the documents; or documents: {doc_id: text}.
        size: how many questions you want.
        llm: the model that writes the questions (any rag-titan LLM).
        verifier: the model that checks them; a different model is better (default: llm).
        output: where to write golden.json; an existing file is never overwritten.
        workspace: the folder of the reply cache.
        seed: the same seed (and cache) gives the same golden set.
        mix: {task_type: share} of the question types; default plan.TYPE_MIX.
        styles: {style: share} of the wordings, inside size; default styles.STYLE_MIX (70%
            natural, the rest rewrites of accepted questions); None for natural ones only.
        workers: questions asked at the same time (threads).
        max_calls: the most real calls to each model; the run stops cleanly at the limit.
        keep_parametric: keep questions the verifier answers without the documents.
        include_review: also write the questions waiting for review (marked by their decision).
        show: print the summary.
        brief: what to test (brief.py): a brief file, its text, or None for the default.
    """
    texts, passages = _documents(files, documents, llm)
    counts = style_counts(size, styles)
    brief, skip, focus = settle_brief(load_brief(brief), passages, texts)
    plan = {**make_plan(passages, counts["natural"], mix, seed, skip=skip, focus=focus),
            "size": size, "styles": counts, "skip": skip}
    context = apply_brief(make_context(llm, verifier, passages, workspace, max_calls,
                                       keep_parametric), brief)
    candidates, stopped = _run(plan, context, workers, seed, texts)

    kept = [c for c in candidates if c["decision"] == "accept"
            or (include_review and c["decision"] == "review")]
    records = [dict(c["record"], decision=c["decision"]) if include_review else c["record"]
               for c in kept]
    quality = quality_of(candidates, records, plan, model_calls(context), stopped)
    quality["documents"] = document_fingerprints(texts)      # evaluate --auto: did they change?
    if brief:
        quality["brief"] = brief_quality(brief, records, skip, focus)
    path, _, _ = write_outputs(free_path(output), records, candidates, quality)
    summary = summary_text(quality, len(texts), path)
    if show:
        print(summary)
    return {"questions": [c["record"] for c in candidates if c["decision"] == "accept"],
            "review": [c["record"] for c in candidates if c["decision"] == "review"],
            "quality": quality, "summary": summary, "path": str(path)}


def _documents(files, documents, llm):
    """({doc_id: text}, passages) of a run, after checking that it has a model."""
    if llm is None:
        raise ValueError("generate_golden needs a model: llm=OllamaLLM('gemma3:4b'), for "
                         "example. Without one, write questions with: rag-titan golden "
                         "--questions questions.txt")
    if callable(documents):
        raise ValueError("generate_golden reads the whole documents: give files= or a dict")
    texts = DocumentSource(files, documents).documents_for(set())
    return texts, [p for name, text in sorted(texts.items()) for p in split_passages(name, text)]


def _run(plan, context, workers, seed, texts):
    """
    Write and verify the answerable questions (topped up, easy ones hardened), then the
    unanswerable ones, then the style rewrites (with the evidence size of their original, from
    the documents' texts); number them.
    """
    wanted = dict(plan["types"])
    done = {kind: 0 for kind in wanted}
    candidates = []

    def keep(candidate):
        _count(candidate, done, wanted, candidates, context)

    stopped = _answerable(plan, context, workers, seed, (done, wanted, keep))
    if not stopped:
        stopped = harden_easy(candidates, context, workers)
    _number(candidates)              # unanswerable questions point to their source by its id
    sources = [c["record"] for c in candidates if c["decision"] == "accept"]
    if not stopped and wanted.get("unanswerable"):
        stopped = unanswerable_waves(sources, context, workers, done, wanted, keep)
    _number(candidates)
    for candidate in candidates:
        if candidate.get("record"):
            candidate["record"].setdefault("style", "natural")
            candidate["record"] = with_size(candidate["record"], texts)   # short, long, ...
    rewrites = {style: n for style, n in plan.get("styles", {}).items() if style != "natural"}
    if not stopped and rewrites:     # rewrites point to their original by its id
        stopped = rewrite_stage(candidates, rewrites, context, workers, seed)
        _number(candidates)
    return candidates, stopped


def _answerable(plan, context, workers, seed, counting):
    """The waves of answerable seeds, then up to TOP_UP_ROUNDS rounds for the types short."""
    done, wanted, keep = counting

    def open_type(item):
        return done.get(item[1]["task_type"], 0) < wanted.get(item[1]["task_type"], 0)

    def ask(item):
        number, item_seed = item
        rng = random.Random(f"{seed}:{number}")
        if "passages" in item_seed:              # comparison, multi-hop, summary
            facts = [context["facts"](passage) for passage in item_seed["passages"]]
            return linked_candidate(item_seed, facts, context, rng)
        return answerable_candidate(item_seed, context["facts"](item_seed["passage"]),
                                    context, rng)

    def still_short():
        return {kind: wanted[kind] - done.get(kind, 0) for kind in wanted
                if kind != "unanswerable" and done.get(kind, 0) < wanted[kind]}

    def run_wave(extra):           # numbers go on, so every seed has its own random generator
        more = [(len(items) + number, item_seed) for number, item_seed in enumerate(extra)]
        items.extend(more)
        return waves(more, ask, workers, open_type, keep)

    items = list(enumerate(plan["seeds"]))
    stopped, plan["top_ups"] = waves(items, ask, workers, open_type, keep), 0
    if not stopped:                # top-up seeds never come from the brief's Skip either
        seedable = [p for p in context["index"].passages if p["id"] not in plan.get("skip", ())]
        stopped, plan["top_ups"] = top_up_rounds(seedable, still_short, run_wave, seed)
    return stopped


def _number(candidates):
    """Give the written questions that have no id yet the next ids: g-0001, g-0002, ..."""
    written = [c for c in candidates if c["decision"] in ("accept", "review")]
    for number, candidate in enumerate(written, start=1):
        if candidate["record"]["id"] is None:
            candidate["record"]["id"] = f"g-{number:04d}"


def _count(candidate, done, wanted, candidates, context):
    """
    Keep a finished candidate and count it when accepted.

    A question with the wording or the evidence of one already kept is dropped as a duplicate.
    An accepted question of a type that already has enough (several finish at once, and types
    are confirmed after writing) is kept out of the set as "surplus".
    """
    candidates.append(candidate)
    if candidate["decision"] not in ("accept", "review"):
        return
    record = candidate["record"]
    spans = {(item["doc_id"], item["start"], item["end"])
             for item in record.get("expected_evidence") or []}
    wording = " ".join(tokenize(record["question"]))
    if wording in context["questions"] or (spans and spans <= context["used"]):
        candidate.update(decision="drop", dropped_because="duplicate: a kept question has "
                                                           "the same wording or evidence")
        return
    kind = record["task_type"]
    if candidate["decision"] == "accept" and done.get(kind, 0) >= wanted.get(kind, 0):
        candidate.update(decision="surplus", dropped_because=f"surplus: enough {kind} questions")
        return
    context["questions"].add(wording)
    context["used"] |= spans
    if candidate["decision"] == "accept":
        done[kind] = done.get(kind, 0) + 1
