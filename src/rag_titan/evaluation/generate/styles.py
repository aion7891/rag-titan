"""
Step C: rewrite accepted questions in other styles; the answer and evidence stay the same.

    keyword_style("How much is the daily meal allowance for travellers?")
    # "daily meal allowance travellers"
    noisy_style("How much is the daily meal allowance for travellers?", rng)
    # "how much is the daily meal allwoance for travellers"
    problems = paraphrase_problems(original, reworded, quotes, shared_terms)

| Style | Made by | Tests a RAG on |
| natural | the original question | the baseline |
| paraphrase | the writing model: same meaning, not the evidence's words | vocabulary mismatch |
| keyword | code: 2 to 5 content words, like a search box | short queries |
| noisy | code: lowercase, no "?", one typo | robustness |

Code makes keyword and noisy rewrites: free, repeatable, and they add no word, so they cannot
change what is asked. A paraphrase must keep every name, code and number, use fewer of the
evidence's words than the original and leave 10% more of its words out of the evidence (a
higher lexical gap: "for each traveller" instead of "for travellers" is not a paraphrase), and
still pass the round trip.
"""

import re

from rag_titan.evaluation.generate.checks import content_words, question_text_problems
from rag_titan.evaluation.generate.classify import NUMBER
from rag_titan.evaluation.generate.difficulty import lexical_gap
from rag_titan.evaluation.generate.graph import rare_terms
from rag_titan.evaluation.generate.offer import names_any
from rag_titan.evaluation.generate.plan import shares
from rag_titan.evaluation.golden_template import STOP_WORDS
from rag_titan.evaluation.stages.text import tokenize

STYLE_MIX = {"natural": 0.70, "paraphrase": 0.15, "keyword": 0.10, "noisy": 0.05}
REWRITES = ("paraphrase", "keyword", "noisy")
MIN_KEYWORDS, MAX_KEYWORDS = 2, 5
MIN_GAIN = 0.1        # a paraphrase leaves at least 10% more of its words out of the evidence
# words a search box does not need, on top of the stop words ("not", "no", "unless" stay)
FILLER = {"about", "all", "am", "any", "as", "be", "been", "could", "each", "every", "from",
          "get", "if", "into", "its", "know", "may", "might", "must", "need", "our", "shall",
          "should", "so", "some", "tell", "than", "their", "them", "then", "there", "they",
          "us", "were", "will", "would"}


def style_counts(size, styles):
    """
    Return {style: how many questions} for a set of `size` questions; natural ones are written.

    Args:
        size: how many questions the set has, rewrites included.
        styles: {style: share}; None or {} means natural questions only.
    """
    if not styles:
        return {"natural": size}
    unknown = sorted(set(styles) - set(STYLE_MIX))
    if unknown:
        raise ValueError(f"Unknown question styles {unknown}; use {sorted(STYLE_MIX)}")
    if not all(isinstance(share, (int, float)) and not isinstance(share, bool) and share >= 0
               for share in styles.values()) or not styles.get("natural"):
        raise ValueError("style shares must be numbers of 0 or more, and natural must be above "
                         "0: rewrites are made from natural questions")
    return {style: count for style, count in shares(size, styles).items()
            if count or style == "natural"}


def keyword_style(question):
    """
    The question as 2 to 5 search words (in their order), or None when it has fewer than 2.

    The words of names, codes and numbers are kept first ("mordane r7"), then the first other
    words: cut after 5 words, a long question would lose its subject. None when the names
    alone need more than 5 words.

    Args:
        question: the original question.
    """
    words = []
    for word in tokenize(question):
        if word not in STOP_WORDS and word not in FILLER and word not in words:
            words.append(word)
    named = {word for term in rare_terms(question) for word in tokenize(term)}
    if len(words) < MIN_KEYWORDS or len(named & set(words)) > MAX_KEYWORDS:
        return None
    room = MAX_KEYWORDS - len(named & set(words))
    others = [word for word in words if word not in named][:room]
    return " ".join(word for word in words if word in named or word in others)


def noisy_style(question, rng):
    """
    The question typed in a hurry: lowercase, no "?", two letters of one word swapped.

    Returns None when no word is long enough for a typo (5 letters or more). Numbers and codes
    are never changed.

    Args:
        question: the original question.
        rng: the random generator of this rewrite, for a repeatable typo.
    """
    text = question.strip().rstrip("?").strip().lower()
    # a swap of two different inner letters (the first and last letters stay, "mm" shows nothing)
    swaps = [match.start() + place for match in re.finditer(r"\b[a-z]{5,}\b", text)
             for place in range(1, len(match.group()) - 2)
             if match.group()[place] != match.group()[place + 1]]
    if not swaps:
        return None
    at = rng.choice(swaps)
    return text[:at] + text[at + 1] + text[at] + text[at + 2:]


def avoid_words(question, quotes):
    """The question's content words that are also in the evidence: what a paraphrase rewords."""
    evidence = set().union(*map(content_words, quotes)) if quotes else set()
    return sorted(content_words(question) & evidence)


def paraphrase_problems(original, reworded, quotes, shared_terms=()):
    """
    Return the problems of a paraphrase as sentences ([] when it passes every code check).

    Args:
        original: the accepted question.
        reworded: the model's paraphrase.
        quotes: the evidence quotes of the record.
        shared_terms: the shared terms of a multi-hop question, which it must not write.
    """
    problems = question_text_problems(reworded)
    if problems:
        return problems
    if tokenize(reworded) == tokenize(original):
        return ["the paraphrase is the original question"]
    lost = sorted(term for term in rare_terms(original) if not names_any(reworded, [term]))
    lost += sorted(set(NUMBER.findall(original)) - set(NUMBER.findall(reworded)))
    if lost:
        problems.append(f"it drops {lost}: keep every name, code and number")
    needed = lexical_gap(original, quotes) + MIN_GAIN
    fewer = len(avoid_words(reworded, quotes)) < len(avoid_words(original, quotes))
    if not fewer or lexical_gap(reworded, quotes) < needed:
        left = avoid_words(reworded, quotes)
        problems.append(f"it still uses the evidence's words: reword {left}")
    if names_any(reworded, shared_terms):
        problems.append("it writes the shared words of a multi-hop question")
    return problems
