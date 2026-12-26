"""
Cut a document into passages of about 200 words, at paragraph and sentence breaks.

    passages = split_passages("hr.md", text)
    passages[0]   # {"id": "hr.md@0-1180", "doc_id": "hr.md", "start": 0, "end": 1180, "text": ...}

Passages are what questions are written from. They are cut the same way whatever chunker the
RAG under test uses, and every one keeps its exact offsets, so a quote found in a passage is
also an exact span of the document.
"""

import re

TARGET_WORDS = 200
MIN_WORDS = 40
PARAGRAPH = re.compile(r"[^\n]+(?:\n(?!\s*\n)[^\n]+)*")
SENTENCE = re.compile(r"[^.!?]+(?:[.!?]+|$)")


def split_passages(doc_id, text, target_words=TARGET_WORDS):
    """
    Return the passages of one document, in order.

    Args:
        doc_id: the document's id (its file name).
        text: the document text.
        target_words: about how many words a passage holds.
    """
    if not isinstance(target_words, int) or isinstance(target_words, bool) or target_words < 20:
        raise ValueError("target_words must be a whole number of at least 20, "
                         f"got {target_words!r}")
    spans = []
    for start, end in _blocks(text, target_words):
        words = len(text[start:end].split())
        if spans and _words(text, spans[-1]) + words <= target_words:
            spans[-1] = (spans[-1][0], end)
        elif spans and _words(text, spans[-1]) < MIN_WORDS:
            spans[-1] = (spans[-1][0], end)
        else:
            spans.append((start, end))
    if len(spans) > 1 and _words(text, spans[-1]) < MIN_WORDS:
        spans[-2:] = [(spans[-2][0], spans[-1][1])]
    return [{"id": f"{doc_id}@{start}-{end}", "doc_id": doc_id, "start": start, "end": end,
             "text": text[start:end]} for start, end in spans]


def _blocks(text, target_words):
    """Paragraphs as (start, end); a paragraph longer than target_words is cut into sentences."""
    for paragraph in PARAGRAPH.finditer(text):
        if not paragraph.group().strip():
            continue
        if len(paragraph.group().split()) <= target_words:
            yield _trimmed(text, paragraph.start(), paragraph.end())
            continue
        for sentence in SENTENCE.finditer(paragraph.group()):
            if sentence.group().strip():
                yield _trimmed(text, paragraph.start() + sentence.start(),
                               paragraph.start() + sentence.end())


def _trimmed(text, start, end):
    """The span without spaces at either end."""
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


def _words(text, span):
    """How many words the span holds."""
    return len(text[span[0]:span[1]].split())
