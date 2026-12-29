"""
Which facts of linked passages the writer of a comparison, multi-hop or summary question sees.

    offered = offer_facts([facts_of_a, facts_of_b], ["arto kell"], used, rng, "comparison")
    # {"A1": fact, "A2": fact, "B1": fact, ...}

Up to 3 unused facts of each passage. Small models write better questions when the right facts
come first and the distracting ones are left out (benchmark B1 with gemma3:4b), so:
- multi-hop: only the facts that name a shared term (the bridge), when each passage has one;
- comparison: the two facts phrased most alike come first, as A1 and B1 ("weighs 550 grams"
  next to "weighs 620 grams", not next to "costs 382 euros");
- otherwise: the facts that name a shared term first.
"""

import re

from rag_titan.evaluation.generate.checks import content_words
from rag_titan.evaluation.generate.graph import rare_terms

MAX_OFFERED = 3
LETTERS = "ABCDE"


def names_any(text, terms):
    """True when the text holds one of the terms as whole words (any case)."""
    return any(re.search(rf"(?<!\w){re.escape(term)}(?!\w)", text, re.I) for term in terms)


def offer_facts(facts_per_passage, terms, used, rng, task_type=None):
    """
    Return {label: fact}, or {} when a passage has no unused fact.

    Args:
        facts_per_passage: the checked facts of each passage of the seed, in seed order.
        terms: the shared terms of the seed.
        used: evidence spans (doc_id, start, end) that already made a question.
        rng: the random generator of this seed.
        task_type: "comparison", "multi_hop" or "summary" (None: shared-term facts first).
    """
    pools = []
    for facts in facts_per_passage:
        free = [fact for fact in facts if (fact["doc_id"], fact["start"], fact["end"]) not in used]
        if not free:
            return {}
        rng.shuffle(free)
        free.sort(key=lambda fact: not names_any(fact["quote"], terms))
        pools.append(free)
    if task_type == "multi_hop" and all(names_any(pool[0]["quote"], terms) for pool in pools):
        pools = [[fact for fact in pool if names_any(fact["quote"], terms)] for pool in pools]
    if task_type == "comparison" and len(pools) == 2:
        pools = _alike_first(pools)
    return {f"{letter}{number}": fact for letter, pool in zip(LETTERS, pools)
            for number, fact in enumerate(pool[:MAX_OFFERED], start=1)}


def _alike_first(pools):
    """The two pools with their most alike facts (one of each) moved to the front."""
    first, second = pools
    # the most alike pair; on a tie the earlier facts (those naming a shared term) win
    i, j = max(((i, j) for i in range(len(first)) for j in range(len(second))),
               key=lambda ij: (_alike(first[ij[0]]["quote"], second[ij[1]]["quote"]),
                               -ij[0], -ij[1]))
    return [[first[i]] + first[:i] + first[i + 1:], [second[j]] + second[:j] + second[j + 1:]]


def _alike(one, other):
    """How alike two quotes are phrased: shared content words, names and numbers left out."""
    words = []
    for quote in (one, other):
        # a unit stays ("kg" of "1.2 kg"): it tells which kind of value the fact gives
        named = {word for term in rare_terms(quote) if not term[0].isdigit()
                 for word in term.split()}
        words.append({word for word in content_words(quote)
                      if word not in named and not any(char.isdigit() for char in word)})
    union = words[0] | words[1]
    return len(words[0] & words[1]) / len(union) if union else 0.0
