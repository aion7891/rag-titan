"""
Apply a brief's Focus and Skip to passages, by code: the same brief always picks the same ones.

    brief, skip_ids, focus_ids = settle_brief(brief, passages, texts)

An item matches a passage when it names the passage's document ("archive/*.md", "old.pdf"), a
heading the passage sits under or holds ("Appendix" matches "Appendix: archived 2024 rules"),
or, for Focus only, when every meaningful word of the item is in the passage ("expense claims"
matches "To claim your expenses ..."). Headings are Markdown "#" lines; other files match by
document name and words.
"""

import re
from fnmatch import fnmatch

from rag_titan.evaluation.brief import without_section
from rag_titan.evaluation.generate.checks import content_words

HEADING = re.compile(r"(?m)^[ \t]*(#{1,6})[ \t]+(.+?)[ \t#]*$")


def brief_passages(brief, passages, texts):
    """
    Return (ids of passages to skip, ids of Focus passages): two sets, empty without a brief.

    Args:
        brief: a loaded brief (brief.load_brief()) or None.
        passages: the passages of every document (generate/passages.py).
        texts: {doc_id: text} of the documents, to find the headings.
    """
    changed = (brief or {}).get("changed", {})
    skip, focus = changed.get("skip") or [], changed.get("focus") or []
    if not skip and not focus:
        return set(), set()
    headings = {doc_id: heading_spans(text) for doc_id, text in texts.items()}
    skip_ids, focus_ids = set(), set()
    for passage in passages:
        titles = titles_of(passage, headings.get(passage["doc_id"], []))
        if any(_names(item, passage["doc_id"], titles) for item in skip):
            skip_ids.add(passage["id"])
        elif any(_names(item, passage["doc_id"], titles) or _words_in(item, passage)
                 for item in focus):
            focus_ids.add(passage["id"])
    return skip_ids, focus_ids


def settle_brief(brief, passages, texts):
    """
    Return (brief, skip ids, focus ids) with a Focus that covers every passage left out of the
    brief: that is the template as written (all your headings), and it changes nothing.

    Args:
        brief: a loaded brief or None.
        passages: the passages of every document.
        texts: {doc_id: text} of the documents.
    """
    skip_ids, focus_ids = brief_passages(brief, passages, texts)
    if not brief or not brief["changed"].get("focus"):
        return brief, skip_ids, focus_ids
    if not focus_ids:
        raise ValueError("No passage matches the brief's Focus "
                         f"{brief['changed']['focus']}: use a document name, a heading or "
                         "words from the documents")
    if len(focus_ids) + len(skip_ids) == len(passages):
        return without_section(brief, "focus"), skip_ids, set()
    return brief, skip_ids, focus_ids


def brief_quality(brief, records, skip_ids, focus_ids):
    """
    Return what the brief did, for the quality report: {"hash", "skipped_passages",
    "focus_questions", "out_of_scope_questions"}.

    Args:
        brief: the loaded brief.
        records: the written records.
        skip_ids: the passages that were skipped.
        focus_ids: the Focus passages.
    """
    seeds = [record.get("provenance", {}).get("seed_passage") for record in records]
    return {"hash": brief["hash"], "skipped_passages": len(skip_ids),
            "focus_questions": sum(seed in focus_ids for seed in seeds if seed),
            "out_of_scope_questions": sum("out_of_scope" in record.get("provenance", {})
                                          for record in records)}


def skip_hits(brief, spans, texts):
    """
    Return the brief's Skip items that name one of the spans (a golden record's evidence).

    Args:
        brief: a loaded brief or None.
        spans: [(doc_id, start, end)].
        texts: {doc_id: text} of the documents.
    """
    hits = []
    for item in ((brief or {}).get("changed", {}).get("skip") or []):
        for doc_id, start, end in spans:
            titles = titles_of({"start": start, "end": end}, heading_spans(texts.get(doc_id, "")))
            if _names(item, doc_id, titles) and item not in hits:
                hits.append(item)
    return hits


def heading_spans(text):
    """
    Return [(start, end, [titles from the top level down])] of every Markdown section.

    Args:
        text: a document's text.
    """
    found = list(HEADING.finditer(text))
    spans, path = [], []
    for number, match in enumerate(found):
        level = len(match.group(1))
        path = path[:level - 1] + [""] * max(0, level - 1 - len(path)) + [match.group(2)]
        end = found[number + 1].start() if number + 1 < len(found) else len(text)
        spans.append((match.start(), end, [title for title in path if title]))
    return spans


def titles_of(passage, spans):
    """
    The headings a passage sits under or holds.

    Args:
        passage: {"start", "end", ...}.
        spans: heading_spans() of its document.
    """
    titles = []
    for start, end, path in spans:
        if start < passage["end"] and end > passage["start"]:
            titles += [title for title in path if title not in titles]
    return titles


def _names(item, doc_id, titles):
    """True when the item is the document's name (a pattern) or one of its headings."""
    wanted = _norm(item)
    if not wanted:
        return False
    if fnmatch(doc_id.lower(), wanted) or doc_id.lower() == wanted:
        return True
    return any(_norm(title) == wanted or re.match(re.escape(wanted) + r"\b", _norm(title))
               for title in titles)


def _words_in(item, passage):
    """True when every meaningful word of a Focus item is in the passage."""
    words = content_words(item)
    return bool(words) and words <= content_words(passage["text"])


def _norm(text):
    """Lower case and single spaces, for comparing names."""
    return " ".join(str(text).lower().split())
