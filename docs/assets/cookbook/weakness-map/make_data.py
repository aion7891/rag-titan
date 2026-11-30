"""
A tiny stand-in for YOUR RAG, so you can read a weakness map without a model.

    python make_data.py

It writes these files:

    golden.json            222 questions about six office policies, each with a type and a topic
    data.json              run 1: the Paris policy never reached the search index (a failed upload)
    data-fixed.json        run 2: Paris is indexed
    data-small.json        run 2 again, on a small test set: every 4th question (56 questions)
    data-small-wobble.json the same small set, but 3 questions now miss

Each data file holds what rag-titan reads: the documents, the chunks, and for every question
what each step returned (retrieved, reranked and context chunk ids, and the answer).
HashEmbedder plays "your embedding model"; picking the best sentence plays "your LLM".
"""

import json

import numpy as np

from rag_titan.chunking import WordChunker
from rag_titan.embeddings import HashEmbedder
from rag_titan.evaluation import build_dataset

OFFICES = ["Berlin office", "Paris office", "Madrid office", "Rome office", "Oslo office",
           "Vienna office"]
ATTRIBUTES = {"vacation days": lambda i: f"{14 + i} days",
              "travel budget": lambda i: f"{500 + 50 * i} euros",
              "notice period": lambda i: f"{30 + 5 * i} weeks"}
MISSING_TOPIC = "parking spaces"        # no document says anything about it
FILLER = ("Staff at {office} are welcome to ask the local team for more details about how "
          "things work here and the team keeps a friendly record of every request.")
WAYS_TO_ASK = ["What is the {a} for {e}?", "Tell me the {a} for {e}.",
               "Please give me the {a} for {e}.", "For {e}, what is the {a}?",
               "I need to find out the {a} for {e}.", "Can you tell me the {a} for {e}?",
               "Show me the {a} for {e}.", "State the {a} for {e}.",
               "Do you know the {a} for {e}?", "What is the {a} of {e}?"]
SMALL_WORDS = set("what is the for and compare which are of tell me please give i need to find "
                  "out can you show state do know".split())
TOP_K = 5
PAIR_ATTRIBUTES = ["vacation days", "travel budget"]
SMALL_EVERY = 4                          # the small test set keeps every 4th question
WOBBLE = 3                               # questions the flaky search loses
NOT_FOUND = "I could not find that in the documents."


def write_documents():
    """Return {file name: text} and the facts [(office, attribute, value, sentence)]."""
    documents, facts = {}, []
    for number, office in enumerate(OFFICES):
        parts = []
        for attribute, make in ATTRIBUTES.items():
            sentence = f"The {attribute} for {office} is {make(number)}."
            parts += [sentence, FILLER.format(office=office)]
            facts.append((office, attribute, make(number), sentence))
        documents[f"{office.split()[0].lower()}.md"] = f"{office} policy. " + " ".join(parts)
    return documents, facts


def write_golden(facts):
    """The golden questions: single facts, comparisons of two offices, unanswerable ones."""
    golden = []
    for number, (office, attribute, value, sentence) in enumerate(facts):
        for way, template in enumerate(WAYS_TO_ASK):
            golden.append({"id": f"f{number}-{way}", "question": template.format(a=attribute,
                                                                                    e=office),
                           "expected_answer": sentence, "required_facts": [value],
                           "expected_evidence": [sentence], "answerable": True,
                           "task_type": "fact", "topic": office, "validated": True})
    for number, (first, second) in enumerate(_pairs(facts)):
        (e1, a1, v1, s1), (e2, _, v2, s2) = first, second
        golden.append({"id": f"m{number}", "question": f"Compare the {a1} for {e1} and {e2}",
                       "expected_answer": f"{s1} {s2}", "required_facts": [v1, v2],
                       "expected_evidence": [s1, s2], "answerable": True,
                       "task_type": "multi_hop", "topic": e1, "validated": True})
    for number, office in enumerate(OFFICES * 2):
        golden.append({"id": f"u{number}", "question": f"What is the {MISSING_TOPIC} for {office}?",
                       "answerable": False, "task_type": "unanswerable", "topic": office,
                       "validated": True})
    return golden


def _pairs(facts):
    """Two facts about the same attribute in two different offices (30 pairs)."""
    by_key = {(office, attribute): fact for fact in facts for office, attribute, *_ in [fact]}
    return [(by_key[(first, attribute)], by_key[(second, attribute)])
            for attribute in PAIR_ATTRIBUTES for i, first in enumerate(OFFICES)
            for second in OFFICES[i + 1:]]


def search_and_answer(question, chunks, vectors, embedder, not_indexed):
    """Search the index, then answer from the best sentences. Returns one run record."""
    query = embedder.embed(question)
    scores = [float(v @ query / ((np.linalg.norm(v) * np.linalg.norm(query)) or 1))
              for v in vectors]
    # best first; equal scores keep the chunk order, so every machine gives the same run
    ranked = sorted(range(len(chunks)), key=lambda i: (-round(scores[i], 9), i))
    order = [chunks[i]["id"] for i in ranked if chunks[i]["doc_id"] not in not_indexed]
    retrieved = order[:TOP_K]
    by_id = {chunk["id"]: chunk["text"] for chunk in chunks}
    answer, abstained = _answer(question, [by_id[i] for i in retrieved])
    return {"retrieved_ids": retrieved, "reranked_ids": retrieved, "context_ids": retrieved,
            "answer": answer, "abstained": abstained}


def _answer(question, texts):
    """Say the two best matching sentences, or decline when a word of the question is missing."""
    sentences = [part.strip() + "." for text in texts for part in text.split(".") if part.strip()]
    words = {w.strip("?,.").lower() for w in question.split()} - SMALL_WORDS
    best = sorted(sentences, key=lambda s: -len(words & _words(s)))[:2]
    if words - set().union(*[_words(s) for s in best] or [set()]):
        return NOT_FOUND, True
    return " ".join(best), False


def _words(sentence):
    """The lower-case words of a sentence, without punctuation."""
    return {word.strip(".,").lower() for word in sentence.split()}


def run_pipeline(documents, golden, not_indexed=()):
    """Run every golden question and return the data file for rag-titan."""
    sources = [{"source": name, "text": text} for name, text in documents.items()]
    chunks = [{"id": c["id"], "text": c["text"], "doc_id": c["source"]}
              for c in WordChunker(chunk_size=60, overlap=0).chunk(sources)]
    embedder = HashEmbedder()
    vectors = [np.array(embedder.embed(chunk["text"])) for chunk in chunks]
    runs = [dict(id=record["id"], **search_and_answer(record["question"], chunks, vectors,
                                                      embedder, not_indexed))
            for record in golden]
    return build_dataset(chunks, runs, golden, documents, require_validated=False)


def break_questions(data, how_many):
    """Make the search miss for the first questions it got right (a flaky search)."""
    right = [query for query in data["queries"]
             if set(query["retrieved_ids"]) & set(query.get("expected_chunk_ids", []))]
    wrong = next(c["id"] for c in data["chunks"] if c["id"] not in right[0]["expected_chunk_ids"])
    for query in right[:how_many]:
        query.update(retrieved_ids=[wrong], reranked_ids=[wrong], context_ids=[wrong],
                     answer=NOT_FOUND, abstained=True)
    return data


def save(name, value):
    """Write a JSON file (compact, so the kit stays small)."""
    with open(name, "w", encoding="utf-8") as file:
        json.dump(value, file, separators=(",", ":"), ensure_ascii=False)
    print(f"wrote {name}")


if __name__ == "__main__":
    documents, facts = write_documents()
    golden = write_golden(facts)
    save("golden.json", golden)
    save("data.json", run_pipeline(documents, golden, not_indexed={"paris.md"}))
    save("data-fixed.json", run_pipeline(documents, golden))
    small = golden[::SMALL_EVERY]
    save("data-small.json", run_pipeline(documents, small))
    save("data-small-wobble.json", break_questions(run_pipeline(documents, small), WOBBLE))
