"""
Seeds of the questions that need several passages: comparison, multi-hop and summary.

    seeds, moved = relational_seeds(passages, usable, {"multi_hop": 8, "summary": 3}, 1.7, rng)
    seeds[0]    # {"passage": A, "passages": [A, B], "task_type": "multi_hop",
                #  "terms": ["arto kell"]}
    moved       # {"summary": 3}: too few groups of linked passages, written as other types

A comparison or multi-hop seed is an edge of the passage graph (generate/graph.py): two
passages that share a rare term. A summary seed is a group: 3 to 5 passages linked by one term.
A type gets at most as many questions as it has distinct edges or groups; the rest is "moved"
and the plan gives it to the single-passage types.
"""

import math

from rag_titan.evaluation.generate.graph import passage_graph

PAIR_TYPES = ("comparison", "multi_hop")
GROUP_TYPES = ("summary",)
RELATIONAL = PAIR_TYPES + GROUP_TYPES
MIN_GROUP, MAX_GROUP = 3, 5


def relational_seeds(passages, usable, wanted, oversample, rng):
    """
    Return (seeds, moved) for the relational types in `wanted`.

    Args:
        passages: every passage, in document order (the graph is built on them).
        usable: the passages long enough to write from; a seed uses only these.
        wanted: {task_type: how many questions} (other types are ignored).
        oversample: seeds planned per wanted question.
        rng: the random generator of the plan.
    """
    kinds = {kind: count for kind, count in wanted.items() if kind in RELATIONAL and count}
    if not kinds:
        return [], {}
    allowed = {passage["id"] for passage in usable}
    graph = passage_graph(passages)
    pairs = [([passages[n] for n in edge["pair"]], edge["terms"]) for edge in graph["edges"]
             if all(passages[n]["id"] in allowed for n in edge["pair"])]
    groups = [([passages[n] for n in numbers], [term])
              for term, numbers in _groups(graph["edges"], rng)
              if all(passages[n]["id"] in allowed for n in numbers)]
    seeds, moved = [], {}
    for kind, count in sorted(kinds.items()):
        pool = list(pairs if kind in PAIR_TYPES else groups)
        if len(pool) < count:
            moved[kind] = count - len(pool)
        if not pool:
            continue
        rng.shuffle(pool)
        planned = math.ceil(min(count, len(pool)) * oversample)
        for number in range(planned):
            members, terms = pool[number % len(pool)]
            seeds.append({"passage": members[0], "passages": list(members), "task_type": kind,
                          "terms": list(terms)})
    return seeds, moved


def _groups(edges, rng):
    """[(term, passage numbers)]: the passages one term links, when there are 3 or more."""
    holders = {}
    for edge in edges:
        for term in edge["terms"]:
            holders.setdefault(term, set()).update(edge["pair"])
    groups, seen = [], set()
    for term, numbers in sorted(holders.items()):
        numbers = sorted(numbers)
        if len(numbers) < MIN_GROUP:
            continue
        if len(numbers) > MAX_GROUP:
            numbers = sorted(rng.sample(numbers, MAX_GROUP))
        if tuple(numbers) not in seen:
            seen.add(tuple(numbers))
            groups.append((term, numbers))
    return groups
