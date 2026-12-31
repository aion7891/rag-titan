"""
Structural blocks found by code: table rows, lists, code and quotes a chunker should keep whole.

    blocks = detect_blocks({"handbook.md": text})
    # [{"doc_id": "handbook.md", "start": 120, "end": 178, "kind": "table row"}, ...]
    ChunkEvaluator().evaluate(chunks, documents=texts, structural_blocks=blocks)
    # -> "structural_integrity": the share of blocks no chunk boundary cuts

The blocks are found by the Markdown chunker's own parser (chunking/markdown/blocks.py):

    table row  each row of a table ("| E-1001 | VPN not reachable | ... |"): a long table may be
               split between rows, but a row cut in two loses its meaning
    list       a whole list (lines that start with "-", "*", "+" or "1.")
    code       a fenced code block
    quote      a quote or a callout ("> **Warning** ...")

Plain text has lists too; tables, code and quotes are found when they are written the Markdown
way.
"""

from rag_titan.chunking.markdown.block_pieces import table_parts
from rag_titan.chunking.markdown.blocks import split_blocks

KINDS = ("table row", "list", "code", "quote")


def detect_blocks(documents):
    """
    Return the table rows, lists, code blocks and quotes of the documents as spans, in order.

    Args:
        documents: {doc_id: text}.

    Returns:
        [{"doc_id", "start", "end", "kind"}], the spans without their blank lines around.
    """
    if not isinstance(documents, dict):
        raise ValueError("documents must be a dict {doc_id: text}")
    blocks = []
    for doc_id, text in sorted(documents.items()):
        start = 0
        for kind, block in split_blocks(text):
            for piece_kind, piece_start, piece_end in _pieces(kind, block, start):
                span = _trimmed(text, piece_start, piece_end)
                if span:
                    blocks.append({"doc_id": doc_id, "start": span[0], "end": span[1],
                                   "kind": piece_kind})
            start += len(block)
    return blocks


def _pieces(kind, block, start):
    """[(kind, start, end)] of what must stay whole in one Markdown block at `start`."""
    if kind == "table":
        header, rows = table_parts(block)
        pieces, at = [], start + len(header)
        for row in rows:
            pieces.append(("table row", at, at + len(row)))
            at += len(row)
        return pieces
    if kind in KINDS:
        return [(kind, start, start + len(block))]
    return []


def block_counts(blocks):
    """
    {"table row": n, "list": n, "code": n, "quote": n} of detected blocks.

    Args:
        blocks: detect_blocks()'s result.
    """
    return {kind: sum(block["kind"] == kind for block in blocks) for kind in KINDS}


def _trimmed(text, start, end):
    """(start, end) without the white space at both ends, or None when nothing is left."""
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return (start, end) if end > start else None
