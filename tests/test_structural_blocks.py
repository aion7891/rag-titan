"""Tests for structural blocks found by code, `evaluate --blocks` and `golden sizes`."""

import json
from pathlib import Path

import pytest
from test_cli_evaluate import fake_parts

import rag_titan.app as app
import rag_titan.evaluation.end_to_end as end_to_end
from rag_titan import cli
from rag_titan.cli_evaluate_blocks import blocks_lines
from rag_titan.evaluation import ChunkEvaluator
from rag_titan.evaluation.stages.blocks import block_counts, detect_blocks

TEXT = ("# Errors\n\nIntro line.\n\n| Code | Meaning |\n|---|---|\n| E-1 | VPN down |\n"
        "| E-2 | Disk full |\n\n- your badge\n- the password\n\n```bash\nsetup --all\n```\n\n"
        "> **Warning** Never run it at home.\n")
EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def texts(found, text=TEXT):
    """The text of each found block."""
    return [(block["kind"], text[block["start"]:block["end"]]) for block in found]


def test_table_rows_lists_code_and_quotes_are_found_with_exact_offsets():
    found = detect_blocks({"it.md": TEXT})
    assert texts(found) == [("table row", "| E-1 | VPN down |"),
                            ("table row", "| E-2 | Disk full |"),
                            ("list", "- your badge\n- the password"),
                            ("code", "```bash\nsetup --all\n```"),
                            ("quote", "> **Warning** Never run it at home.")]
    assert all(block["doc_id"] == "it.md" for block in found)
    assert block_counts(found) == {"table row": 2, "list": 1, "code": 1, "quote": 1}


def test_plain_text_has_no_blocks_and_documents_come_in_name_order():
    assert detect_blocks({"a.txt": "One paragraph.\n\nAnother one.\n"}) == []
    found = detect_blocks({"b.md": "- x\n- y\n", "a.md": "- p\n- q\n"})
    assert [block["doc_id"] for block in found] == ["a.md", "b.md"]
    with pytest.raises(ValueError, match="documents must be a dict"):
        detect_blocks(["- x"])


def test_the_hand_labelled_blocks_of_the_chunker_example_are_all_found():
    handbook = EXAMPLES / "structured_docs" / "it_handbook.md"
    if not handbook.exists():
        pytest.skip("the examples folder is not here")
    text = handbook.read_text(encoding="utf-8")
    gold = json.loads((EXAMPLES / "chunker_gold.json").read_text())["handbook_blocks"]
    assert sorted(found for _, found in texts(detect_blocks({"h": text}), text)) == sorted(gold)


def test_the_chunking_stage_scores_the_blocks_kept_whole():
    found = detect_blocks({"it.md": TEXT})
    cut = TEXT.index("Disk")                        # a boundary inside the second row
    chunks = [{"id": "c1", "text": TEXT[:cut], "start": 0, "end": cut},
              {"id": "c2", "text": TEXT[cut:], "start": cut, "end": len(TEXT)}]
    scores = ChunkEvaluator().evaluate(chunks, documents={"it.md": TEXT},
                                       structural_blocks=found)
    assert scores["structural_integrity"] == pytest.approx(4 / 5)


def test_the_line_after_the_report_names_the_blocks_and_the_share_kept():
    found = detect_blocks({"it.md": TEXT})
    line = blocks_lines({"structural_blocks": found}, {"chunking": {"structural_integrity": 0.8}})
    assert line == ["Structural blocks: 5 found in --files (2 table rows, 1 list, 1 code "
                    "block, 1 quote): 80% kept whole by the chunker."]
    assert "none found" in blocks_lines({"structural_blocks": []}, {})[0]
    assert blocks_lines({}, {}) == []


@pytest.fixture
def project(tmp_path, monkeypatch):
    """A Markdown document with a table, a golden file, and fakes instead of Ollama."""
    monkeypatch.setattr(end_to_end, "build_rag_parts", fake_parts)
    monkeypatch.setattr(app, "build_rag_parts", fake_parts)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "it.md").write_text(TEXT, encoding="utf-8")
    golden = [{"id": "q1", "question": "What is E-2?", "expected_evidence": ["Disk full"],
               "expected_answer": "Disk full", "required_facts": ["Disk full"]}]
    (tmp_path / "golden.json").write_text(json.dumps(golden), encoding="utf-8")
    return tmp_path


def test_evaluate_blocks_adds_structural_integrity_to_the_report(project, capsys):
    base = ["evaluate", "--files", "it.md", "--golden", "golden.json", "--k", "3"]
    cli.main([*base, "--output", "plain.json"])
    cli.main([*base, "--output", "blocks.json", "--blocks"])
    plain = json.loads((project / "plain.json").read_text(encoding="utf-8"))
    blocks = json.loads((project / "blocks.json").read_text(encoding="utf-8"))
    assert plain["chunking"]["structural_integrity"] is None
    assert blocks["chunking"]["structural_integrity"] is not None
    assert "Structural blocks: 5 found in --files" in capsys.readouterr().out


@pytest.mark.parametrize("extra, message", [
    (["--input", "data.json"], "with --input, put \"structural_blocks\" in the data file"),
    (["--runs", "logs.jsonl", "--golden", "golden.json"], "--blocks goes with --files"),
    (["--questions", "q.json"], "--blocks goes with --files"),
])
def test_blocks_goes_with_the_golden_or_auto_runs_only(project, extra, message):
    with pytest.raises(SystemExit, match=message):
        cli.main(["evaluate", "--files", "it.md", "--blocks", *extra])


def test_golden_sizes_labels_the_file_and_says_what_is_missing(project, capsys):
    cli.main(["golden", "sizes", "golden.json", "--files", "it.md"])
    out = capsys.readouterr().out
    assert "evidence of 1 question: 1 short, 0 long, 0 crossing. Saved: golden.json" in out
    assert "Every evidence is short" in out
    saved = json.loads((project / "golden.json").read_text(encoding="utf-8"))
    assert saved[0]["evidence_size"] == "short"


@pytest.mark.parametrize("extra, message", [
    (["golden.json"], "give --files"), (["--files", "it.md"], "give the golden file"),
    (["golden.json", "--files", "it.md", "--size", "3"], "drop --size"),
    (["missing.json", "--files", "it.md"], "not found"),
])
def test_golden_sizes_stops_with_a_clear_message(project, extra, message):
    with pytest.raises(SystemExit, match=message):
        cli.main(["golden", "sizes", *extra])
