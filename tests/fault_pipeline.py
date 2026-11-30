"""
A tiny offline RAG pipeline that can be broken one stage at a time.

It is used to check the failure attribution: break one stage, and the failure code of
that stage must become the most common one. No model is needed; the pipeline is made
of rag-titan's own chunker and hash embedder and of plain functions.

    data = run_pipeline(fault="small_chunks")      # input for RAGEvaluator
"""

import random
import zlib

import numpy as np

from rag_titan.chunking import WordChunker
from rag_titan.embeddings import HashEmbedder
from rag_titan.evaluation import build_dataset

ENTITIES = ["Berlin office", "Paris office", "Madrid office", "Rome office", "Oslo office",
            "Vienna office", "Lisbon office", "Dublin office"]
# attribute -> value for entity number i
ATTRIBUTES = {"vacation days": lambda i: f"{14 + i} days",
              "travel budget": lambda i: f"{500 + 50 * i} euros",
              "notice period": lambda i: f"{30 + 5 * i} weeks"}
MISSING = "parking spaces"      # no document says anything about it
FILLER = ("Staff at {entity} are welcome to ask the local team for more details about how "
          "things work here and the team keeps a friendly record of every request.")
STOP = {"what", "is", "the", "for", "and", "compare", "which", "are", "of", "tell", "me",
        "please", "give", "i", "need", "to", "find", "out", "can", "you", "show", "state", "do",
        "know"}
PHRASINGS = ["What is the {a} for {e}?", "Tell me the {a} for {e}.",
             "Please give me the {a} for {e}.", "For {e}, what is the {a}?",
             "I need to find out the {a} for {e}.", "Can you tell me the {a} for {e}?",
             "Show me the {a} for {e}.", "State the {a} for {e}.",
             "Do you know the {a} for {e}?", "What is the {a} of {e}?"]
FAULTS = ["healthy", "small_chunks", "random_embeddings", "random_retrieval", "single_shot",
          "reverse_rerank", "truncated_context", "ignores_context", "always_refuses",
          "never_abstains"]


def corpus():
    """Return ({doc_id: text}, [(entity, attribute, value, sentence)])."""
    documents, facts = {}, []
    for number, entity in enumerate(ENTITIES):
        sentences = []
        for attribute, make in ATTRIBUTES.items():
            sentence = f"The {attribute} for {entity} is {make(number)}."
            sentences += [sentence, FILLER.format(entity=entity)]
            facts.append((entity, attribute, make(number), sentence))
        documents[f"{entity.split()[0].lower()}.md"] = f"{entity} policy. " + " ".join(sentences)
    return documents, facts


def golden(facts):
    """Single-fact questions, two-fact questions and questions the documents cannot answer."""
    records = []
    for number, (entity, attribute, value, sentence) in enumerate(facts):
        records.append({"id": f"s{number}", "question": f"What is the {attribute} for {entity}?",
                        "expected_answer": sentence, "required_facts": [value],
                        "expected_evidence": [sentence], "answerable": True})
    for number in range(0, 18, 3):
        (e1, a1, v1, s1), (e2, _, v2, s2) = facts[number], facts[number + 3]
        records.append({"id": f"m{number}", "question": f"Compare the {a1} for {e1} and {e2}",
                        "expected_answer": f"{s1} {s2}", "required_facts": [v1, v2],
                        "expected_evidence": [s1, s2], "answerable": True})
    for number, entity in enumerate(ENTITIES[:6]):
        records.append({"id": f"u{number}", "question": f"What is the {MISSING} for {entity}?",
                        "answerable": False})
    return records


def many_golden(facts):
    """240 single-fact questions: every fact asked 10 ways, tagged with its topic (the office)."""
    return [{"id": f"p{number}-{way}", "question": template.format(a=attribute, e=entity),
             "expected_answer": sentence, "required_facts": [value], "answerable": True,
             "expected_evidence": [sentence], "topic": entity, "task_type": "fact"}
            for number, (entity, attribute, value, sentence) in enumerate(facts)
            for way, template in enumerate(PHRASINGS)]


def run_pipeline(fault="healthy", seed=0, records=None, blind=()):
    """
    Run every golden question through the pipeline and return RAGEvaluator's input.

    Args:
        fault: one of FAULTS.
        records: the golden questions (default: golden()).
        blind: documents the retriever cannot see: their chunks are never returned.
    """
    documents, facts = corpus()
    size = 7 if fault == "small_chunks" else 60
    sources = [{"source": name, "text": text} for name, text in documents.items()]
    chunks = [{"id": c["id"], "text": c["text"], "doc_id": c["source"]}
              for c in WordChunker(chunk_size=size, overlap=0).chunk(sources)]
    embedder = HashEmbedder()
    vectors = _vectors(chunks, embedder, fault, seed)
    records = records or golden(facts)
    query_vectors = {r["id"]: _embed(r["question"], embedder, fault, seed) for r in records}
    rng = random.Random(seed)
    runs = [_answer(r, chunks, vectors, query_vectors[r["id"]], (fault, blind), rng)
            for r in records]

    data = build_dataset(chunks, runs, records, documents, require_validated=False)
    data["embeddings"] = {"vectors": {c["id"]: v.tolist() for c, v in zip(chunks, vectors)},
                          "query_vectors": {k: v.tolist() for k, v in query_vectors.items()}}
    return data


def _embed(text, embedder, fault, seed):
    """Embed a text; the "random_embeddings" fault gives every text a random vector."""
    if fault == "random_embeddings":
        return np.random.default_rng(zlib.crc32(text.encode()) + seed).normal(size=64)
    return np.array(embedder.embed(text))


def _vectors(chunks, embedder, fault, seed):
    return [_embed(chunk["text"], embedder, fault, seed) for chunk in chunks]


def _answer(record, chunks, vectors, query_vector, setup, rng):
    """Retrieve, rerank, pack the context and answer one question."""
    fault, blind = setup
    top_k = 1 if fault == "single_shot" else 5
    scores = [float(v @ query_vector / (np.linalg.norm(v) * np.linalg.norm(query_vector) or 1))
              for v in vectors]
    order = [chunks[i]["id"] for i in np.argsort(scores)[::-1]
             if chunks[i]["doc_id"] not in blind]
    retrieved = order[:top_k]
    if fault == "random_retrieval":
        retrieved = rng.sample([c["id"] for c in chunks], top_k)
    reranked = retrieved[::-1][:2] if fault == "reverse_rerank" else retrieved[:3]
    by_id = {c["id"]: c["text"] for c in chunks}
    context = _context(reranked, by_id, 30 if fault == "truncated_context" else 10_000)
    answer, abstained = _generate(record["question"], [by_id[i] for i in context], fault)
    return {"id": record["id"], "retrieved_ids": retrieved, "reranked_ids": reranked,
            "context_ids": context, "answer": answer, "abstained": abstained}


def _context(ids, by_id, budget):
    """The chunks that fit in `budget` words, in order."""
    kept, used = [], 0
    for chunk_id in ids:
        used += len(by_id[chunk_id].split())
        if used > budget:
            break
        kept.append(chunk_id)
    return kept


def _generate(question, texts, fault):
    """Answer from the context like an extractive model; the faults break it in one way."""
    if fault == "ignores_context":
        return "The answer is 42 days.", False
    if fault == "always_refuses":
        return "I could not find that in the documents.", True
    sentences = [s.strip() + "." for text in texts for s in text.split(".") if s.strip()]
    words = {w.strip("?,.").lower() for w in question.split()} - STOP
    best = sorted(sentences, key=lambda s: -len(words & _words(s)))[:2]
    seen = set().union(*[_words(s) for s in best]) if best else set()
    if words - seen and fault != "never_abstains":
        return "I could not find that in the documents.", True
    return " ".join(best) or "No idea.", False


def _words(sentence):
    """The lower-case words of a sentence, without punctuation."""
    return {word.strip(".,").lower() for word in sentence.split()}
