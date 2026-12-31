"""
What to try for a weak spot: a failure code, and the kind of question it concentrates in.

    advice("RETRIEVAL_PARTIAL", "task_type", "multi_hop")
    # {"general": "search again ...", "rag_titan": 'rag_type="iterative" or "rag_fusion"'}

The first matching rule wins: rules that name a slice come before the general rule of
each code. "general" is for any pipeline; "rag_titan" names the setting that does it in
one line. These are starting points taken from how the failure happens, not guarantees.
"""

# (code, slice key, slice values (None: any value), general advice, rag-titan setting);
# a rule with no slice key fits every slice
RULES = [
    ("RETRIEVAL_PARTIAL", "task_type", {"multi_hop", "comparison"},
     "search more than once, or search several rewrites of the question",
     'rag_type="iterative" or "rag_fusion"'),
    ("RETRIEVAL_MISS", "style", {"paraphrase", "keyword", "noisy"},
     "add keyword search, or search with a drafted answer instead of the question",
     'retriever="hybrid" or rag_type="hyde"'),
    ("CHUNKING_SPLIT", "evidence_size", {"long", "crossing"},
     "the evidence is long or crosses a paragraph or heading: use bigger chunks with overlap, "
     "or chunk by structure",
     'a larger chunk_size and chunk_overlap, chunker="markdown", or rag_type="parent_child"'),
    ("CHUNKING_SPLIT", "task_type", {"procedural", "numeric", "conditional"},
     "chunk by structure so steps, tables and exceptions stay together",
     'chunker="markdown" or "heading", or rag_type="parent_child"'),
    ("RETRIEVAL_MISS", "topic", None,
     "check that the documents of this topic were parsed and indexed: search finds nothing "
     "of it; then try keyword search",
     'rag-titan index --files <the documents of this topic>, then retriever="hybrid"'),
    ("FALSE_ANSWER", None, None,
     "check the evidence before answering, and tighten the instruction to decline",
     'rag_type="corrective"'),
    ("CHUNKING_SPLIT", None, None,
     "use bigger chunks or overlap so a fact is not cut in two",
     "a larger chunk_size, chunk_overlap, or rag_type=\"parent_child\""),
    ("EMBEDDING_MISS", None, None,
     "try another embedding model; check questions and chunks are embedded the same way",
     "another embed_model"),
    ("RETRIEVAL_MISS", None, None,
     "add keyword search, rewrite the question, or return more results",
     'retriever="hybrid", rag_type="rag_fusion", or a larger top_k'),
    ("RETRIEVAL_PARTIAL", None, None,
     "search again for what is still missing",
     'rag_type="iterative" or "rag_fusion"'),
    ("RERANK_DROP", None, None,
     "change the reranker, keep more results, or remove it",
     'reranker="none" or a larger top_n'),
    ("CONTEXT_DROP", None, None,
     "give the model more context, remove duplicates, or order it by relevance",
     "a larger top_n (more chunks in the context)"),
    ("OVER_REFUSAL", None, None,
     "the prompt is too cautious: allow answers the context supports",
     "a softer abstention instruction in the answer prompt"),
    ("FORBIDDEN_CLAIM", None, None,
     "the answer says what the golden question rules out: check for outdated or conflicting "
     "passages, and ask for answers only from the context",
     'rag_type="corrective", or a stricter grounding instruction in the answer prompt'),
    ("HALLUCINATION", None, None,
     "ask for answers only from the context, with citations",
     "a stricter grounding instruction in the answer prompt, or another llm_model"),
    ("INCOMPLETE", None, None,
     "ask for every part of the answer, and check the context order and the output length",
     "an answer prompt that lists the parts to answer"),
    ("WRONG_ANSWER", None, None,
     "the evidence was present: check the prompt, conflicting passages and the model",
     "another llm_model"),
]


def advice(code, key, value):
    """
    Return {"general": ..., "rag_titan": ...} for a failure code in a slice, or None.

    Args:
        code: a failure code such as "RETRIEVAL_MISS".
        key: the slice key, e.g. "task_type".
        value: the slice value, e.g. "multi_hop".
    """
    for rule_code, rule_key, values, general, titan in RULES:
        if rule_code != code:
            continue
        if rule_key is None or (rule_key == key and (values is None or value in values)):
            return {"general": general, "rag_titan": titan}
    return None
