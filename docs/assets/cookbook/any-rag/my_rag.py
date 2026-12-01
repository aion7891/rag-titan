"""
A tiny stand-in for YOUR RAG, so you can try evaluate_any() without a model.

    from my_rag import answer
    answer("What is the vacation days for Paris office?", top_k=3)

    python my_rag.py --log logs.jsonl      # answer every golden question, write a log file

It chunks the files in documents/, searches them with hash vectors (HashEmbedder plays "your
embedding model") and answers with the best matching sentences (that plays "your LLM"). Like
most frameworks it returns passages as text with their file name, never rag-titan's ids.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from rag_titan.chunking import WordChunker
from rag_titan.embeddings import HashEmbedder

HERE = Path(__file__).parent
SMALL_WORDS = set("what is the for and compare which are of tell me please give".split())
NOT_FOUND = "I could not find that in the documents."
MODEL = HashEmbedder()                                   # <- your embedding model


def load_index():
    """Indexing: chunk every document and embed every chunk."""
    sources = [{"source": path.name, "text": path.read_text(encoding="utf-8")}
               for path in sorted((HERE / "documents").glob("*.md"))]
    chunks = WordChunker(chunk_size=60, overlap=0).chunk(sources)
    return chunks, [np.array(MODEL.embed(chunk["text"])) for chunk in chunks]


CHUNKS, VECTORS = load_index()


def search(question, top_k):
    """The top_k chunks by cosine; equal scores keep the chunk order, so every run is the same."""
    query = np.array(MODEL.embed(question))
    scores = [float(v @ query / ((np.linalg.norm(v) * np.linalg.norm(query)) or 1))
              for v in VECTORS]
    best = sorted(range(len(CHUNKS)), key=lambda i: (-round(scores[i], 9), i))[:top_k]
    return [CHUNKS[i] for i in best]


def answer(question, top_k=3):
    """Answer one question, and say what was found: the shape evaluate_any() reads."""
    hits = search(question, top_k)
    passages = [{"text": hit["text"], "doc_id": hit["source"]} for hit in hits]
    text, declined = write_answer(question, [hit["text"] for hit in hits])
    return {"answer": text, "retrieved": passages, "context": passages, "abstained": declined,
            # made up: a stand-in has no real latency; a real system reports its own
            "latency_ms": 40.0 + 15.0 * top_k}


def write_answer(question, texts):
    """The two sentences that share the most words with the question; decline if one is missing."""
    sentences = [part.strip() + "." for text in texts for part in text.split(".") if part.strip()]
    wanted = words(question) - SMALL_WORDS
    best = sorted(sentences, key=lambda sentence: -len(wanted & words(sentence)))[:2]
    if wanted - set().union(*[words(sentence) for sentence in best] or [set()]):
        return NOT_FOUND, True
    return " ".join(best), False


def words(text):
    """The lower-case words of a text, without punctuation."""
    return {word.strip("?,.").lower() for word in text.split()}


def write_log(path, top_k):
    """Answer every golden question and log it, with the field names a framework might use."""
    golden = json.loads((HERE / "golden.json").read_text(encoding="utf-8"))
    with open(path, "w", encoding="utf-8") as log:
        for record in golden:
            output = answer(record["question"], top_k)
            log.write(json.dumps({"query": record["question"], "response": output["answer"],
                                  "docs": output["retrieved"], "context": output["context"],
                                  "abstained": output["abstained"],
                                  "latency_ms": output["latency_ms"]}) + "\n")
    print(f"wrote {path}: {len(golden)} questions")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="the stand-in RAG")
    parser.add_argument("--log", required=True, help="write a JSON Lines log here")
    parser.add_argument("--top-k", type=int, default=3)
    arguments = parser.parse_args()
    write_log(arguments.log, arguments.top_k)
