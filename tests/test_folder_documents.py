"""A folder of documents is read file by file; only a folder with OKF content is a bundle."""

import zipfile
from pathlib import Path

import pytest
from test_cli_evaluate import fake_parts

import rag_titan.app as app
from rag_titan import RAGTitan
from rag_titan.evaluation import collect_dataset
from rag_titan.evaluation.adapters.documents import expand_files
from rag_titan.loaders.loader_registry import supported_files
from rag_titan.okf.files import has_okf_content
from rag_titan.pipelines.indexing_pipeline import is_bundle, with_folder_files

EXAMPLE_BUNDLE = Path(__file__).parent.parent / "examples" / "okf_bundle"
GOLDEN = [{"id": "q1", "question": "How many leave days do I get?",
           "expected_answer": "20 leave days.", "expected_evidence": ["You get 20 leave days"]}]


def write(folder, files):
    """Write {relative path: text} under folder; return the folder."""
    for name, text in files.items():
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return folder


@pytest.fixture
def docs(tmp_path):
    """A plain folder of policies: Markdown with and without frontmatter, a subfolder."""
    return write(tmp_path / "docs", {
        "hr.md": "You get 20 leave days every year.",
        "it/laptops.md": "---\ntitle: Laptops\n---\nRemote work needs a laptop.",
        "index.md": "# Policies\n\n* [HR](hr.md)",
        "notes.csv": "not read", ".hidden/secret.md": "never read"})


def test_a_plain_folder_is_not_a_bundle_and_gives_its_files(docs):
    assert not has_okf_content(docs) and not is_bundle(docs)
    names = [Path(path).relative_to(docs).as_posix() for path in with_folder_files([docs])]
    assert names == ["hr.md", "index.md", "it/laptops.md"]
    assert supported_files(docs) == [docs / "hr.md", docs / "index.md", docs / "it/laptops.md"]
    assert expand_files(docs) == [str(docs / name) for name in names]
    assert with_folder_files([str(docs / "hr.md")]) == [str(docs / "hr.md")]


def test_okf_content_makes_a_folder_a_bundle(tmp_path):
    versioned = write(tmp_path / "a", {"index.md": '---\nokf_version: "0.3"\n---\n# Home'})
    concept = write(tmp_path / "b", {"metrics/margin.md": "---\ntype: Metric\n---\nBody"})
    assert has_okf_content(versioned) and has_okf_content(concept) and is_bundle(concept)
    assert with_folder_files([concept]) == [concept]            # a bundle stays one path
    not_okf = write(tmp_path / "c", {
        "index.md": "---\ntype: Home\n---\n",               # index.md is never a concept
        "sub/index.md": '---\nokf_version: "0.3"\n---\n',   # only the root index.md counts
        "log.md": "---\ntype: Log\n---\n", ".drafts/x.md": "---\ntype: Metric\n---\n",
        "page.md": "type: Metric\n\nno frontmatter", "empty.md": "---\ntype:\n---\n"})
    assert not has_okf_content(not_okf)
    if EXAMPLE_BUNDLE.is_dir():
        assert has_okf_content(EXAMPLE_BUNDLE)
    archive = tmp_path / "bundle.zip"
    with zipfile.ZipFile(archive, "w") as handle:
        handle.writestr("hr.md", "plain")
    assert is_bundle(archive) and not is_bundle(tmp_path / "missing")
    assert not is_bundle(tmp_path / "missing.zip")


def test_evaluate_indexes_a_folder_of_documents(docs, monkeypatch):
    monkeypatch.setattr(app, "build_rag_parts", fake_parts)
    dataset = collect_dataset(RAGTitan(), [str(docs)], GOLDEN)
    assert sorted(dataset["documents"]) == ["hr.md", "index.md", "laptops.md"]
    assert dataset["queries"][0]["expected_chunk_ids"]          # the quote is in a chunk


def test_a_folder_without_readable_files_is_named(tmp_path, caplog):
    empty = write(tmp_path / "empty", {"data.csv": "a,b"})
    assert with_folder_files([str(empty)]) == []
    assert "No file rag-titan can read in the folder" in caplog.text
