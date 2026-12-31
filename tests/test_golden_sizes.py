"""Tests for evidence sizes: the rule, the labels, the slice, readiness and the generator."""

import json

import pytest
from generate_fakes import DOCUMENTS, Models

from rag_titan.evaluation import generate_golden, golden_from_questions, load_golden
from rag_titan.evaluation.analysis.advice import advice
from rag_titan.evaluation.analysis.slices import question_metadata, slice_keys
from rag_titan.evaluation.golden_score.readiness import stage_readiness
from rag_titan.evaluation.golden_sizes import evidence_size, label_sizes, size_counts, with_size

TEXT = ("# Travel\n\nBook trains early. Flights need approval.\n\n"
        "- upload receipts\n- add the approval number\n\n"
        "## Meals\n\nThe meal allowance is 40 euros a day.\n")
DOCS = {"t.md": TEXT}


def span(text):
    """The span of the text in t.md."""
    start = TEXT.index(text)
    return {"doc_id": "t.md", "start": start, "end": start + len(text)}


def size(*evidence, **extra):
    """The size of a record with this evidence."""
    return evidence_size({"id": "g1", "question": "?", "expected_evidence": list(evidence),
                          **extra}, DOCS)


def test_one_short_sentence_is_short():
    assert size("The meal allowance is 40 euros a day.") == "short"
    assert size(span("Flights need approval.")) == "short"


def test_two_sentences_a_list_or_many_words_are_long():
    assert size("Book trains early. Flights need approval.") == "long"
    assert size("- upload receipts\n- add the approval number") == "long"
    words = [f"w{n}" for n in range(26)]
    many, fewer = " ".join(words) + ".", " ".join(words[:25]) + "."
    assert evidence_size({"expected_evidence": [many]}, {"m.md": many}) == "long"
    assert evidence_size({"expected_evidence": [fewer]}, {"m.md": fewer}) == "short"


def test_a_blank_line_or_a_heading_inside_makes_it_crossing():
    assert size(span("Flights need approval.\n\n- upload receipts")) == "crossing"
    assert size(span("add the approval number\n\n## Meals")) == "crossing"
    # blank lines around the evidence are not inside it
    assert size(span("\n\nThe meal allowance is 40 euros a day.\n")) == "short"


def test_the_biggest_span_decides_and_some_records_have_no_size():
    assert size("Flights need approval.", span("upload receipts\n- add")) == "long"
    assert size("Flights need approval.", answerable=False) is None
    assert evidence_size({"expected_chunk_ids": ["c1"]}, DOCS) is None
    assert size("not in the document") is None


def test_with_size_sets_or_removes_the_label():
    record = {"id": "g1", "question": "?", "expected_evidence": ["Flights need approval."]}
    assert with_size(record, DOCS)["evidence_size"] == "short"
    stale = dict(record, expected_evidence=["not there"], evidence_size="long")
    assert "evidence_size" not in with_size(stale, DOCS)


def golden(tmp_path):
    """A golden file of four questions: short, long, crossing, and unanswerable."""
    records = [{"id": "g1", "question": "Meals?", "expected_evidence": ["40 euros a day."]},
               {"id": "g2", "question": "Trains?",
                "expected_evidence": ["Book trains early. Flights need approval."]},
               {"id": "g3", "question": "Receipts?", "expected_evidence": [
                   span("Flights need approval.\n\n- upload receipts")]},
               {"id": "g4", "question": "Gym?", "answerable": False}]
    path = tmp_path / "golden.json"
    path.write_text(json.dumps(records), encoding="utf-8")
    return path


def test_label_sizes_writes_the_labels_and_counts_them(tmp_path):
    path = golden(tmp_path)
    counts = label_sizes(path, DOCS)
    assert counts == {"short": 1, "long": 1, "crossing": 1, "none": 0}
    sizes = {r["id"]: r.get("evidence_size") for r in load_golden(path)}
    assert sizes == {"g1": "short", "g2": "long", "g3": "crossing", "g4": None}
    assert (tmp_path / "golden.original.json").exists()
    assert size_counts(load_golden(path)) == counts       # read back from the labels


def test_a_wrong_label_stops_loading():
    with pytest.raises(ValueError, match="'evidence_size' must be one of short, long, crossing"):
        load_golden([{"id": "g1", "question": "?", "evidence_size": "huge"}])


def test_reports_slice_by_evidence_size_and_advise_for_long_evidence():
    golden = [{"id": "g1", "question": "?", "evidence_size": "crossing"}]
    metadata = question_metadata(golden, [{"id": "g1"}])
    assert metadata["g1"]["evidence_size"] == "crossing"
    assert "evidence_size" in slice_keys(metadata)
    tip = advice("CHUNKING_SPLIT", "evidence_size", "crossing")
    assert "crosses a paragraph or heading" in tip["general"]
    assert "evidence is long" not in advice("CHUNKING_SPLIT", "topic", "x")["general"]


def test_readiness_counts_the_sizes_and_asks_for_long_ones(tmp_path):
    records = load_golden(golden(tmp_path))
    plain = stage_readiness(records)[0]["note"]
    assert plain == "3 questions with evidence quotes or spans; add expected_evidence " \
                    "quotes: the chunker is scored on keeping them whole (5 or more advised)"
    assert stage_readiness(records, DOCS)[0]["note"].endswith("(1 short, 1 long, 1 crossing)")

    short = [{"id": f"g{n}", "question": "?", "expected_evidence": ["40 euros a day."],
              "evidence_size": "short"} for n in range(5)]
    note = stage_readiness(short)[0]["note"]
    assert note.startswith("5 questions with evidence quotes or spans (5 short, 0 long")
    assert "add questions with long or crossing evidence" in note


def test_the_generator_labels_the_sizes_it_writes(tmp_path):
    models = Models()
    generate_golden(documents=DOCUMENTS, size=6, llm=models.writer, verifier=models.verifier,
                    output=tmp_path / "golden.json", workspace=tmp_path / "ws", show=False)
    records = load_golden(tmp_path / "golden.json")
    answerable = [r for r in records if r.get("answerable") is not False]
    assert answerable and all(r["evidence_size"] == evidence_size(r, DOCUMENTS)
                              for r in answerable)
    assert all("evidence_size" not in r for r in records if r.get("answerable") is False)


def test_your_own_questions_get_their_sizes_too(tmp_path):
    models = Models()
    asked = ["How long do I have to return my laptop?"]
    golden_from_questions(asked, documents=DOCUMENTS, llm=models.writer,
                          verifier=models.verifier, output=tmp_path / "g.json",
                          workspace=tmp_path / "ws", show=False)
    records = load_golden(tmp_path / "g.json")
    assert records and all(r["evidence_size"] == evidence_size(r, DOCUMENTS) for r in records
                           if r.get("expected_evidence"))


def test_a_heading_without_a_blank_line_still_crosses():
    text = "Step one is done.\n## Next\nStep two."
    assert evidence_size({"expected_evidence": [text]}, {"s.md": text}) == "crossing"


def test_the_score_reads_the_sizes_and_crossing_evidence_needs_no_advice(tmp_path):
    from rag_titan.evaluation.golden_score import golden_score
    records = load_golden(golden(tmp_path))
    note = golden_score(records, documents=DOCS)["readiness"][0]["note"]
    assert note.endswith("(1 short, 1 long, 1 crossing)")
    crossing = [{"id": f"g{n}", "question": "?", "evidence_size": "crossing" if n else "short",
                 "expected_evidence": ["x"]} for n in range(5)]
    assert "add questions with long" not in stage_readiness(crossing)[0]["note"]
