"""
Difficulty is measured from the record and the passages, not asked from a model.

    D = 0.35 g + 0.20 h + 0.30 d + 0.15 r       below 0.30 easy, up to 0.55 medium, above hard

g, lexical gap: 1 - |question words in the evidence| / |question words| (content words). A
question that reuses the evidence wording is easy for keyword search.
h, hops: (evidence passages - 1) / 2, at most 1.
d, distractors: other passages that BM25 scores at least 90% as high as the best gold passage
for this question, out of the top 50: min(count, 10) / 10. Many look-alikes make it harder.
r, reasoning: 0 for fact, numeric, procedural; 0.5 for conditional; 1 for multi-hop.
"""

from rag_titan.evaluation.generate.checks import content_words

WEIGHTS = {"gap": 0.35, "hops": 0.20, "distractors": 0.30, "reasoning": 0.15}
REASONING = {"fact": 0.0, "numeric": 0.0, "procedural": 0.0, "conditional": 0.5,
             "comparison": 0.5, "summary": 0.5, "multi_hop": 1.0}
EASY_BELOW, HARD_ABOVE = 0.30, 0.55
CLOSE_SHARE = 0.9
TOP = 50


def lexical_gap(question, quotes):
    """The share of the question's content words that are not in the evidence."""
    words = content_words(question)
    if not words:
        return 0.0
    evidence = set().union(*map(content_words, quotes)) if quotes else set()
    return 1 - len(words & evidence) / len(words)


def distractors(question, gold, index):
    """How many non-gold passages score almost as high as the best gold one (0 to 10)."""
    scores = index.scores(question)
    best = max((scores.get(number, 0.0) for number in gold), default=0.0)
    if best <= 0:
        return 10                     # the question shares no word with its own evidence
    ranked = sorted(scores.items(), key=lambda item: -item[1])[:TOP]
    close = [number for number, score in ranked
             if number not in gold and score >= CLOSE_SHARE * best]
    return min(len(close), 10)


def difficulty(record, index):
    """Return {"difficulty_score", "difficulty", "signals"} of a record."""
    quotes = [item["quote"] for item in record.get("expected_evidence") or []]
    gold = index.gold(record)
    signals = {"gap": lexical_gap(record["question"], quotes),
               "hops": min(max(len(gold) - 1, 0), 2) / 2,
               "distractors": distractors(record["question"], gold, index) / 10,
               "reasoning": REASONING.get(record.get("task_type"), 0.0)}
    score = sum(WEIGHTS[name] * value for name, value in signals.items())
    level = "easy" if score < EASY_BELOW else "medium" if score <= HARD_ABOVE else "hard"
    return {"difficulty_score": round(score, 3), "difficulty": level,
            "signals": {name: round(value, 3) for name, value in signals.items()}}
