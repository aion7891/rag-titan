"""Tests for the document fingerprints written with a golden set (evaluate --auto reads them)."""

import json

from rag_titan.evaluation.generate.fingerprints import (
    changed_documents,
    document_fingerprints,
    read_documents,
    saved_fingerprints,
)


def test_a_fingerprint_changes_with_the_text_only():
    one = document_fingerprints({"a.md": "Leave is 28 days.", "b.md": "Badges are grey."})
    assert list(one) == ["a.md", "b.md"] and len(one["a.md"]) == 16
    assert document_fingerprints({"a.md": "Leave is 28 days."})["a.md"] == one["a.md"]
    assert document_fingerprints({"a.md": "Leave is 30 days."})["a.md"] != one["a.md"]


def test_changed_added_and_removed_documents_are_named():
    saved = document_fingerprints({"a.md": "one", "b.md": "two", "c.md": "three"})
    now = {"a.md": "one", "b.md": "two, changed", "d.md": "four"}
    assert changed_documents(saved, now) == {"changed": ["b.md"], "added": ["d.md"],
                                             "removed": ["c.md"]}
    assert changed_documents(saved, {"a.md": "one", "b.md": "two", "c.md": "three"}) == \
        {"changed": [], "added": [], "removed": []}
    assert changed_documents(None, now) is None                     # cannot tell


def test_fingerprints_are_read_from_the_quality_file_next_to_the_set(tmp_path):
    golden = tmp_path / "golden-v2.json"
    assert saved_fingerprints(golden) is None                       # no quality file
    quality = tmp_path / "golden-v2.quality.json"
    quality.write_text(json.dumps({"counts": {}}), encoding="utf-8")
    assert saved_fingerprints(golden) is None                       # written before 0.16.6
    quality.write_text("not json", encoding="utf-8")
    assert saved_fingerprints(golden) is None
    quality.write_text(json.dumps(["a list"]), encoding="utf-8")
    assert saved_fingerprints(golden) is None
    quality.write_text(json.dumps({"documents": ["a.md"]}), encoding="utf-8")
    assert saved_fingerprints(golden) is None
    quality.write_text(json.dumps({"documents": {"a.md": "123"}}), encoding="utf-8")
    assert saved_fingerprints(golden) == {"a.md": "123"}


def test_documents_are_read_from_folders_as_the_generator_reads_them(tmp_path):
    (tmp_path / "docs" / ".hidden").mkdir(parents=True)
    (tmp_path / "docs" / "leave.md").write_text("Leave is 28 days.", encoding="utf-8")
    (tmp_path / "docs" / ".hidden" / "x.md").write_text("Hidden.", encoding="utf-8")
    assert read_documents([str(tmp_path / "docs")]) == {"leave.md": "Leave is 28 days."}
