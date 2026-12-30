"""
Fingerprints of the documents a golden set was written from: did they change since?

    quality["documents"] = document_fingerprints(texts)          # when the set is written
    changes = changed_documents(quality.get("documents"), texts) # later, before it is used
    # {"changed": ["leave.md"], "added": [], "removed": []}, or None when it cannot tell

A golden set is right for the documents it was written from. When a policy changes, an
expected answer can turn wrong without anyone noticing: `rag-titan evaluate --auto` compares
the fingerprints and names the documents that changed, were added or were removed.
"""

import hashlib
import json
from pathlib import Path

from rag_titan.evaluation.adapters.documents import DocumentSource


def document_fingerprints(texts):
    """
    Return {doc_id: short sha256 of its text}.

    Args:
        texts: {doc_id: text} of the documents.
    """
    return {doc_id: hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
            for doc_id, text in sorted(texts.items())}


def read_documents(files):
    """{doc_id: text} of the files and folders, read as generate_golden() reads them."""
    return DocumentSource(files, None).documents_for(set())


def saved_fingerprints(golden_path):
    """
    The fingerprints in the golden set's .quality.json, or None (no file, or written before
    rag-titan 0.16.6).

    Args:
        golden_path: the golden file (golden.json -> golden.quality.json next to it).
    """
    path = Path(golden_path)
    quality = path.with_name(f"{path.stem}.quality.json")
    if not quality.is_file():
        return None
    try:
        saved = json.loads(quality.read_text(encoding="utf-8")).get("documents")
    except (json.JSONDecodeError, AttributeError):
        return None
    return saved if isinstance(saved, dict) else None


def changed_documents(saved, texts):
    """
    Return {"changed", "added", "removed"} (sorted doc ids), or None when saved is None.

    Args:
        saved: the fingerprints written with the set, or None.
        texts: {doc_id: text} of the documents now.
    """
    if saved is None:
        return None
    now = document_fingerprints(texts)
    return {"changed": sorted(name for name in now if name in saved and saved[name] != now[name]),
            "added": sorted(name for name in now if name not in saved),
            "removed": sorted(name for name in saved if name not in now)}
