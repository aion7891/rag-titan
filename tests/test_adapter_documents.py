"""Tests for where documents come from, placing returned text, and stand-in gold chunks."""

import pytest

from rag_titan.evaluation.adapters.documents import DocumentSource, needed_documents
from rag_titan.evaluation.adapters.placement import locate, place_texts, stand_in_gold

DOCS = {"hr.md": "Leave policy.\nYou get 20 leave days\nevery year.",
        "it.md": "Remote work is fine."}


def chunk(text, doc_id=None, chunk_id="c1"):
    return {"id": chunk_id, "text": text, "doc_id": doc_id}


def test_locate_finds_exact_text_and_text_with_other_spacing():
    assert locate("Remote work", DOCS["it.md"]) == (0, 11)
    start, end = locate("You get  20 leave days every year.", DOCS["hr.md"])
    assert DOCS["hr.md"][start:end] == "You get 20 leave days\nevery year."
    assert locate("not there", DOCS["hr.md"]) is None and locate("   ", DOCS["hr.md"]) is None


def test_placed_chunks_take_the_documents_words_and_exact_offsets():
    placed, warnings = place_texts([chunk("You get 20 leave days every year.", "hr.md")], DOCS)
    assert warnings == []
    assert placed[0]["text"] == "You get 20 leave days\nevery year."
    assert DOCS["hr.md"][placed[0]["start"]:placed[0]["end"]] == placed[0]["text"]


def test_a_chunk_without_doc_id_is_found_in_any_document():
    placed, _ = place_texts([chunk("Remote work is fine.")], DOCS)
    assert placed[0]["doc_id"] == "it.md"


@pytest.mark.parametrize("item, words", [
    (chunk("Remote work", "hr.md"), "its text is not in 'hr.md'"),
    (chunk("Remote work", "pay.md"), "its document 'pay.md' is not among the documents"),
    (chunk("Unknown text"), "not in any document: it counts as not gold"),
    ({"id": "c9", "text": None, "doc_id": None}, "only an id came back"),
])
def test_text_that_cannot_be_placed_is_a_warning_not_a_crash(item, words):
    placed, warnings = place_texts([item], DOCS)
    assert placed == [] and len(warnings) == 1 and words in warnings[0]


def test_text_found_in_several_documents_uses_the_first_and_says_so():
    docs = {"b.md": "Same text.", "a.md": "Same text."}
    placed, warnings = place_texts([chunk("Same text.")], docs)
    assert placed[0]["doc_id"] == "a.md" and "is in 2 documents" in warnings[0]


def golden_record(evidence, **extra):
    return {"id": "q1", "question": "?", "expected_evidence": evidence, **extra}


def test_evidence_no_returned_chunk_holds_becomes_a_stand_in_gold_chunk():
    extra = stand_in_gold([golden_record(["Remote work is fine."])], [], DOCS)
    assert extra == [{"id": "gold:it.md:0-20", "doc_id": "it.md", "start": 0, "end": 20,
                      "text": "Remote work is fine."}]


def test_no_stand_in_when_a_returned_chunk_overlaps_the_evidence():
    placed, _ = place_texts([chunk("Remote work", "it.md")], DOCS)
    assert stand_in_gold([golden_record(["Remote work is fine."])], placed, DOCS) == []


def test_no_stand_in_for_unanswerable_or_id_labelled_questions_and_one_per_span():
    records = [golden_record(["Remote work is fine."], answerable=False),
               golden_record(["Remote work is fine."], expected_chunk_ids=["c1"]),
               golden_record(["Remote work is fine."]), golden_record(["Remote work is fine."])]
    assert len(stand_in_gold(records, [], DOCS)) == 1


def test_evidence_that_is_not_in_the_documents_names_the_question():
    with pytest.raises(ValueError, match="Question 'q1'"):
        stand_in_gold([golden_record(["missing quote"])], [], DOCS)


# ---- where documents come from ----

def test_files_and_folders_load_with_file_names_as_ids(tmp_path):
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "hr.md").write_text("Leave: 20 days.", encoding="utf-8")
    (tmp_path / "docs" / "notes.xyz").write_text("ignored", encoding="utf-8")
    (tmp_path / "docs" / ".hidden").mkdir()
    (tmp_path / "docs" / ".hidden" / "x.md").write_text("hidden", encoding="utf-8")
    (tmp_path / "it.txt").write_text("Remote work.", encoding="utf-8")
    source = DocumentSource(files=[tmp_path / "docs", str(tmp_path / "it.txt")])
    assert source.documents_for(set()) == {"hr.md": "Leave: 20 days.", "it.txt": "Remote work."}


def test_two_files_with_one_name_and_missing_files_are_refused(tmp_path):
    for folder in ("a", "b"):
        (tmp_path / folder).mkdir()
        (tmp_path / folder / "hr.md").write_text("x", encoding="utf-8")
    with pytest.raises(ValueError, match="Two files are called 'hr.md'"):
        DocumentSource(files=[tmp_path / "a", tmp_path / "b"])
    with pytest.raises(FileNotFoundError):
        DocumentSource(files=[tmp_path / "nope.md"])


def test_a_function_is_asked_only_for_the_documents_needed():
    asked = []

    def fetch(doc_id):
        asked.append(doc_id)
        return f"text of {doc_id}"

    source = DocumentSource(documents=fetch)
    assert source.documents_for({"b.md", "a.md"}) == {"a.md": "text of a.md",
                                                        "b.md": "text of b.md"}
    assert asked == ["a.md", "b.md"]


def test_needed_documents_come_from_evidence_labels_and_returned_chunks():
    golden = [golden_record([{"doc_id": "hr.md", "start": 0, "end": 5}]),
              {"id": "q2", "question": "?", "required_evidence_ids": ["it.pdf#p3"]}]
    needed = needed_documents(golden, [{"doc_id": "x.md"}, {"doc_id": None}], lazy=True)
    assert needed == {"hr.md", "it.pdf", "x.md"}


def test_a_quote_without_its_document_is_refused_when_documents_come_from_a_function():
    with pytest.raises(ValueError, match="evidence must name its document"):
        needed_documents([golden_record(["a quote"])], [], lazy=True)
    assert needed_documents([golden_record(["a quote"])], [], lazy=False) == set()


@pytest.mark.parametrize("kwargs, words", [
    ({"files": ["a.md"], "documents": {"a.md": "x"}}, "files or documents, not both"),
    ({"documents": ["text"]}, "must be a dict"),
    ({"documents": {"a.md": 3}}, "Document 'a.md' must be a text"),
])
def test_bad_document_sources_are_refused(kwargs, words):
    with pytest.raises(ValueError, match=words):
        DocumentSource(**kwargs)


def test_a_function_that_returns_no_text_is_refused():
    with pytest.raises(ValueError, match="must return the document's text"):
        DocumentSource(documents=lambda doc_id: None).documents_for({"a.md"})
