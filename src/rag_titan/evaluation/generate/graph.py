"""
The passage graph: pairs of passages that are related but not the same.

    graph = passage_graph(passages)
    graph["edges"][0]        # {"pair": (3, 17), "weight": 2.3, "terms": ["arto kell"]}
    graph["neighbours"][3]   # [17, 8]: the passages linked to passage 3, strongest first

Comparison and multi-hop questions need two passages, a summary needs several on one subject.
Two passages are linked when they share a rare term: a name ("Arto Kell", "Saltmere"), a code
("K4") or a number with its unit ("24 hours"). Rare means in 2 passages at least and in
max(5, 1% of the passages) at most: a word in every passage links nothing. They must not be
near copies, 90% of the same content words (a copy makes a fake multi-hop question that either
passage answers alone; documents written from one template share far less) and must
come from different documents, or from far apart in one. An edge weighs the summed IDF of its
shared terms; an edge stays when it is among the 5 strongest of one of its passages.

Terms are found by rules, not a model. That is crude on purpose: the graph only proposes
candidates, the writer and the verifier decide whether a real link exists.
"""

import math
import re

from rag_titan.evaluation.generate.checks import content_words

# one space, or one line break (documents wrap lines inside a sentence)
GAP = r"(?:[ \t]+|[ \t]*\n[ \t]*)"
# a name word ("Saltmere"), an acronym ("HR") or a code ("K4"); several in a row make one name
WORD = r"(?:[A-Z][a-z]+|[A-Z]{1,3}\d+[A-Za-z\d]*|[A-Z]{2,6}(?![a-z]))"
NAME = re.compile(rf"\b{WORD}(?:{GAP}{WORD})*\b")
NUMBER_UNIT = re.compile(rf"(?<![\w.,])\d+(?:[.,]\d+)?(?:-?%|(?:{GAP}|-)[A-Za-z]{{2,}})")
HEADING = re.compile(r"(?m)^([ \t]*#+[ \t].*?)[ \t]*$")
SENTENCE_START = re.compile(r"(?:[.!?:;]\s+|\n\s*(?:[#>*-]+\s*)?)$")
# capitalised only because they start a sentence: "Every Wendro E1 lamp" names "Wendro E1"
LEADING = {"a", "after", "all", "an", "any", "at", "before", "by", "during", "each", "every",
           "for", "from", "her", "his", "if", "in", "its", "no", "on", "once", "our", "some",
           "that", "the", "their", "these", "this", "those", "to", "when", "with", "your"}
UNIT_STOP = {"and", "are", "for", "has", "per", "the", "was", "were", "with", "of", "or", "to"}
TOP_EDGES = 5
MIN_DF, MAX_DF_FLOOR, MAX_DF_SHARE = 2, 5, 0.01
MAX_OVERLAP = 0.9        # templated documents (product sheets) share 50-90%; a real copy 98%
MIN_APART = 5            # passages (about 1,000 words) between two linked ones of one document


def rare_terms(text):
    """
    The candidate terms of a text, lowercase: names, codes and numbers with a unit.

    Args:
        text: a passage.
    """
    terms = set()
    text = HEADING.sub(r"\1.", text)      # a heading ends like a sentence: no name runs past it
    for match in NAME.finditer(text):
        words = match.group().split()
        if _starts_sentence(text, match.start()):
            if words[0].lower() in LEADING:
                words = words[1:]
            elif len(words) == 1 and not any(char.isdigit() for char in words[0]):
                words = []                # "Request leave ...": a verb, not a name
        if words:
            terms.add(" ".join(words).lower())
    for match in NUMBER_UNIT.finditer(text):
        term = re.sub(r"[\s-]+", " ", match.group().lower())
        if term.split()[-1] not in UNIT_STOP:
            terms.add(term)
    return terms


def _starts_sentence(text, start):
    """True when the word at start opens the text, a sentence, a line or a heading."""
    if not text[:start].strip(" \t\n#>*-"):
        return True
    return SENTENCE_START.search(text[max(0, start - 8):start]) is not None


def passage_graph(passages, top=TOP_EDGES):
    """
    Return {"edges", "neighbours"} of the passages (numbered by their place in the list).

    Args:
        passages: the passages of every document (from split_passages()), in document order.
        top: how many edges each passage keeps, strongest first.
    """
    if not isinstance(top, int) or isinstance(top, bool) or top < 1:
        raise ValueError(f"top must be a whole number of at least 1, got {top!r}")
    found = [rare_terms(passage["text"]) for passage in passages]
    weights = _term_weights(found)
    shared = {}
    for term in weights:
        holders = [number for number, terms in enumerate(found) if term in terms]
        for place, first in enumerate(holders):
            for second in holders[place + 1:]:
                shared.setdefault((first, second), []).append(term)
    places, words = _places(passages), [content_words(p["text"]) for p in passages]
    edges = [{"pair": pair, "weight": round(sum(weights[t] for t in terms), 3),
              "terms": sorted(terms)} for pair, terms in sorted(shared.items())
             if _apart(passages, places, *pair) and not _copies(words[pair[0]], words[pair[1]])]
    return _strongest(edges, len(passages), top)


def _term_weights(found):
    """{rare term: IDF}: terms in MIN_DF passages at least and in the rare limit at most."""
    total = len(found)
    limit = max(MAX_DF_FLOOR, int(MAX_DF_SHARE * total))
    counts = {}
    for terms in found:
        for term in terms:
            counts[term] = counts.get(term, 0) + 1
    return {term: math.log(1 + total / count) for term, count in counts.items()
            if MIN_DF <= count <= limit}


def _places(passages):
    """Each passage's place inside its own document (0 for the first passage of a document)."""
    seen, places = {}, []
    for passage in passages:
        places.append(seen.get(passage["doc_id"], 0))
        seen[passage["doc_id"]] = places[-1] + 1
    return places


def _apart(passages, places, first, second):
    """Different documents, or MIN_APART passages or more apart in one."""
    if passages[first]["doc_id"] != passages[second]["doc_id"]:
        return True
    return abs(places[first] - places[second]) >= MIN_APART


def _copies(first, second):
    """Near copies: they share MAX_OVERLAP or more of the smaller one's content words."""
    smaller = min(len(first), len(second))
    return smaller > 0 and len(first & second) / smaller >= MAX_OVERLAP


def _strongest(edges, count, top):
    """Keep every edge that is among the `top` strongest of one of its two passages."""
    ranked = sorted(edges, key=lambda edge: (-edge["weight"], edge["pair"]))
    best = {}
    for place, edge in enumerate(ranked):
        for number in edge["pair"]:
            best.setdefault(number, []).append(place)
    chosen = {place for places in best.values() for place in places[:top]}
    kept = [edge for place, edge in enumerate(ranked) if place in chosen]
    neighbours = {number: [] for number in range(count)}
    for edge in kept:
        first, second = edge["pair"]
        neighbours[first].append(second)
        neighbours[second].append(first)
    return {"edges": kept, "neighbours": neighbours}
