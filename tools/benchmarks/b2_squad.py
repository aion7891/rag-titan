"""
B2's data: human-labelled questions from SQuAD 2.0 dev, and corrupted copies of them.

    path = download(".rag_titan_eval/b2")            # once; nothing is committed or shipped
    documents, human, corrupted = build_b2(load_squad(path), size=100, seed=0)

SQuAD 2.0 (Rajpurkar et al., CC BY-SA 4.0) has questions people wrote about Wikipedia
paragraphs, with the answer marked in the paragraph by several people. Each becomes a golden
record: the first answer; as its required fact the shortest answer within it that someone
marked ("Adriatic" in "the Adriatic"); and its paragraph as evidence (what the people who
wrote it read). Two corrupted copies test that the checker is not just saying yes: one with
the answer of another question of the same article ("answer swapped"), one with another
paragraph of the article as evidence, which does not hold the answer ("evidence moved").
"""

import json
import random
import re
import urllib.request
from pathlib import Path

URL = "https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json"
PER_ARTICLE = 3


def download(folder):
    """Return the path of dev-v2.0.json in folder, downloading it the first time."""
    path = Path(folder) / "dev-v2.0.json"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(".part")
        urllib.request.urlretrieve(URL, partial)          # about 4 MB
        partial.rename(path)
    return path


def load_squad(path):
    """The articles of a SQuAD JSON file: [{"title", "paragraphs": [...]}]."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("data"), list):
        raise ValueError(f"{path} is not a SQuAD file (no 'data' list)")
    return data["data"]


def paragraph_span(doc_id, context):
    """The whole paragraph as an evidence span."""
    return {"doc_id": doc_id, "start": 0, "end": len(context), "quote": context}


def build_b2(articles, size=100, seed=0):
    """
    Return (documents, human records, corrupted records) for size questions.

    Args:
        articles: from load_squad().
        size: how many human records (at most PER_ARTICLE per article, for variety).
        seed: the same seed picks the same questions.
    """
    rng = random.Random(seed)
    order = list(range(len(articles)))
    rng.shuffle(order)
    documents, human, corrupted = {}, [], []
    for number in order:
        if len(human) >= size:
            break
        article = articles[number]
        docs = {f"{article['title']}#{i}": p["context"]
                for i, p in enumerate(article["paragraphs"])}
        questions = _answerable(article, docs)
        picked = rng.sample(questions, min(PER_ARTICLE, len(questions), size - len(human)))
        if not picked:
            continue
        documents.update(docs)
        for item in picked:
            record = _record(f"h-{len(human) + 1:03d}", item)
            human.append(record)
            corrupted += _corruptions(record, item, questions, docs, rng)
    return documents, human, corrupted


def _answerable(article, docs):
    """The article's answerable questions whose marked answer is really at its offset."""
    found = []
    for i, paragraph in enumerate(article["paragraphs"]):
        doc_id, context = f"{article['title']}#{i}", paragraph["context"]
        for qa in paragraph["qas"]:
            if qa.get("is_impossible") or not qa["answers"]:
                continue
            answer = qa["answers"][0]
            start, text = answer["answer_start"], answer["text"].strip()
            if text and context[start:start + len(text)] == text:
                found.append({"question": qa["question"].strip(), "answer": text,
                              "fact": _shortest(qa["answers"], text),
                              "doc_id": doc_id,
                              "evidence": paragraph_span(doc_id, context)})
    return found


def _shortest(answers, first):
    """
    The shortest answer the people marked that is whole words of the first one ("the Adriatic"
    -> "Adriatic"); another answer ("civil disobedience" for "use the arrest") is not taken.
    """
    texts = [item["text"].strip() for item in answers]
    inside = [text for text in texts
              if text and re.search(rf"(?<!\w){re.escape(text)}(?!\w)", first)]
    return min(inside, key=len, default=first)


def _record(record_id, item):
    """A golden record from one SQuAD question, labelled as its authors marked it."""
    return {"id": record_id, "question": item["question"], "expected_answer": item["answer"],
            "required_facts": [item["fact"]], "answerable": True, "task_type": "fact",
            "expected_evidence": [item["evidence"]], "validated": False}


def _corruptions(record, item, questions, docs, rng):
    """The answer-swapped and evidence-moved copies of a record (when the article allows)."""
    made, quote = [], item["evidence"]["quote"].lower()
    swaps = [q for q in questions if q["fact"].lower() not in quote
             and item["fact"].lower() not in q["answer"].lower()]
    if swaps:
        other = rng.choice(swaps)
        made.append({**record, "id": f"{record['id']}-swap", "expected_answer": other["answer"],
                     "required_facts": [other["fact"]], "corruption": "answer swapped"})
    moved = [doc_id for doc_id, text in docs.items()
             if doc_id != item["doc_id"] and item["fact"].lower() not in text.lower()]
    if moved:
        doc_id = rng.choice(moved)
        made.append({**record, "id": f"{record['id']}-moved",
                     "expected_evidence": [paragraph_span(doc_id, docs[doc_id])],
                     "corruption": "evidence moved"})
    return made
