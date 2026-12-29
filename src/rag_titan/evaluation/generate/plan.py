"""
Decide which passages to write questions from, and which type of question each.

    plan = make_plan(passages, size=50, seed=0)
    plan["types"]       # {"fact": 15, "procedural": 8, "numeric": 5, "comparison": 5,
                        #  "multi_hop": 7, "summary": 2, "conditional": 3, "unanswerable": 5}
    plan["seeds"]       # [{"passage": {...}, "task_type": "fact"}, ...]
    plan["moved"]       # {"summary": 2}: too few linked passages, written as other types

Questions are spread over the documents by the square root of their size: a document four times
longer gets twice as many questions, so one huge file cannot take them all. More seeds than
questions are planned (oversample), because some candidates fail their checks. The same seed
gives the same plan.

Comparison, multi-hop and summary seeds are linked passages (generate/relational.py). When the
documents have too few links for them (a few short documents often have none), their share is
moved to the single-passage types by the mix, and plan["moved"] says how many.

A brief (brief.py) can name passages to skip (no seed comes from them; the checks still read
them) and Focus passages (FOCUS_SHARE of the single-passage seeds come from them).
"""

import math
import random

from rag_titan.evaluation.generate.relational import RELATIONAL, relational_seeds

# the design's default mix (part 1.1); shares are scaled, so they need not add up to 1
TYPE_MIX = {"fact": 0.30, "procedural": 0.15, "numeric": 0.10, "comparison": 0.10,
            "multi_hop": 0.15, "summary": 0.05, "conditional": 0.05, "unanswerable": 0.10}
ANSWERABLE = ("fact", "procedural", "numeric", "conditional")      # one passage each
MIN_SEED_WORDS = 25
OVERSAMPLE = 1.7
FOCUS_SHARE = 0.6      # of the single-passage seeds, from the brief's Focus passages


def shares(total, weights):
    """Split a whole number by weights, largest remainders first, so the parts add up to total."""
    whole = sum(weights.values())
    if total < 0 or whole <= 0:
        raise ValueError("total must be 0 or more and the weights must add up to more than 0")
    exact = {key: total * weight / whole for key, weight in weights.items()}
    parts = {key: int(value) for key, value in exact.items()}
    left = total - sum(parts.values())
    for key in sorted(exact, key=lambda key: (parts[key] - exact[key], str(key)))[:left]:
        parts[key] += 1
    return parts


def make_plan(passages, size, mix=None, seed=0, oversample=OVERSAMPLE, skip=(), focus=()):
    """
    Return {"size", "types", "seeds", "moved"}: how many questions of each type, the seeds to
    try, and the relational questions moved to other types for want of linked passages.

    Args:
        passages: the passages of every document (from split_passages()).
        size: how many questions are wanted.
        mix: {task_type: share}; default TYPE_MIX.
        seed: the random seed, for a repeatable plan.
        oversample: seeds planned per wanted answerable question.
        skip: ids of passages no seed may come from (the brief's Skip).
        focus: ids of passages most single-passage seeds come from (the brief's Focus).
    """
    if not isinstance(size, int) or isinstance(size, bool) or size < 1:
        raise ValueError(f"size must be a whole number of at least 1, got {size!r}")
    mix = dict(mix or TYPE_MIX)
    unknown = sorted(set(mix) - set(TYPE_MIX))
    if unknown:
        raise ValueError(f"Unknown question types {unknown}; use {sorted(TYPE_MIX)}")
    if skip:
        passages = [p for p in passages if p["id"] not in skip]
    usable = [p for p in passages if len(p["text"].split()) >= MIN_SEED_WORDS]
    if not usable:
        left = " outside the brief's Skip" if skip else ""
        raise ValueError(f"No passage{left} has {MIN_SEED_WORDS} words or more to write "
                         "questions from")
    types = shares(size, mix)
    rng = random.Random(seed)
    linked, moved = relational_seeds(passages, usable, types, oversample, rng)
    types = _move(types, moved, mix)
    wanted = {kind: types.get(kind, 0) for kind in ANSWERABLE if types.get(kind, 0)}
    total = math.ceil(sum(wanted.values()) * oversample) if wanted else 0
    picked = _passages(usable, total, rng, focus) if total else []
    kinds = [kind for kind, count in (shares(total, wanted) if total else {}).items()
             for _ in range(count)]
    rng.shuffle(kinds)
    seeds = [{"passage": p, "task_type": kind} for p, kind in zip(picked, kinds)] + linked
    rng.shuffle(seeds)               # the types fill side by side, wave after wave
    return {"size": size, "types": types, "seeds": seeds, "moved": moved}


def _move(types, moved, mix):
    """Give the moved relational questions to the single-passage types, by their mix share."""
    if not moved:
        return types
    types = {kind: count - moved.get(kind, 0) for kind, count in types.items()}
    targets = {kind: mix[kind] for kind in ANSWERABLE if mix.get(kind)} or {"fact": 1}
    for kind, count in shares(sum(moved.values()), targets).items():
        types[kind] = types.get(kind, 0) + count
    return {kind: count for kind, count in types.items()
            if count or kind not in RELATIONAL}


def _passages(usable, total, rng, focus=()):
    """`total` passages: FOCUS_SHARE of them from the Focus passages, when some are."""
    focused = [p for p in usable if p["id"] in focus]
    if not focused or len(focused) == len(usable):
        return _spread(usable, total, rng)
    first = math.ceil(total * FOCUS_SHARE)
    picked = _spread(focused, first, rng) + _spread(usable, total - first, rng)
    rng.shuffle(picked)
    return picked


def _spread(usable, total, rng):
    """`total` passages, spread over documents by the square root of their size."""
    by_doc = {}
    for passage in usable:
        by_doc.setdefault(passage["doc_id"], []).append(passage)
    weights = {doc: math.sqrt(sum(len(p["text"].split()) for p in items))
               for doc, items in sorted(by_doc.items())}
    picked = []
    for doc, count in shares(total, weights).items():
        pool = list(by_doc[doc])
        rng.shuffle(pool)
        picked += [pool[n % len(pool)] for n in range(count)]
    rng.shuffle(picked)
    return picked
