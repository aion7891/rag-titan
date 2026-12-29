"""Tests for applying a brief's Focus and Skip to passages, the brief file and `golden brief`."""

import pytest

from rag_titan import cli
from rag_titan.evaluation.brief import load_brief
from rag_titan.evaluation.brief_match import (
    brief_passages,
    heading_spans,
    settle_brief,
    titles_of,
)
from rag_titan.evaluation.brief_template import brief_text, write_brief_file
from rag_titan.evaluation.generate.passages import split_passages

FILLER = " ".join(f"Rule {n} says the team keeps the records up to date." for n in range(14))
DOCS = {
    "travel.md": f"# Travel policy\n\n## Hotels\n\nHotels cost under 150 euros. {FILLER}\n\n"
                 f"## Expense claims\n\nClaim your expenses within 30 days. {FILLER}",
    "archive/old.md": f"# Appendix: archived 2024 rules\n\nThe old meal allowance. {FILLER}",
}


def passages():
    return [p for name, text in sorted(DOCS.items()) for p in split_passages(name, text)]


def ids(found, doc_id, word):
    return {p["id"] for p in passages() if p["doc_id"] == doc_id and word in p["text"]} <= found


def test_headings_give_the_path_from_the_top_level_down():
    spans = heading_spans(DOCS["travel.md"])
    assert [path for _, _, path in spans] == [["Travel policy"], ["Travel policy", "Hotels"],
                                              ["Travel policy", "Expense claims"]]
    claims = next(p for p in passages() if "Claim your" in p["text"])
    assert "Expense claims" in titles_of(claims, spans)


def test_skip_matches_a_document_pattern_or_the_start_of_a_heading():
    for item in ("archive/*.md", "Appendix"):
        skip, focus = brief_passages(load_brief(f"Skip: {item}"), passages(), DOCS)
        assert skip == {p["id"] for p in passages() if p["doc_id"] == "archive/old.md"}
        assert focus == set()


def test_a_word_inside_a_heading_is_not_a_heading_match():
    skip, _ = brief_passages(load_brief("Skip: archived"), passages(), DOCS)
    assert skip == set()


def test_focus_matches_a_heading_or_every_word_of_the_item():
    _, focus = brief_passages(load_brief("Focus: Hotels"), passages(), DOCS)
    assert focus and ids(focus, "travel.md", "Hotels cost")
    _, focus = brief_passages(load_brief("Focus: expense claims"), passages(), DOCS)
    assert focus and ids(focus, "travel.md", "Claim your")


def test_a_parent_heading_covers_everything_under_it():
    _, focus = brief_passages(load_brief("Focus: Travel policy"), passages(), DOCS)
    assert focus == {p["id"] for p in passages() if p["doc_id"] == "travel.md"}


def test_a_skipped_passage_is_never_a_focus_one():
    skip, focus = brief_passages(load_brief("Skip: travel.md. Focus: Hotels"), passages(), DOCS)
    assert skip and not (skip & focus)


def test_the_unedited_template_settles_to_no_brief():
    brief = load_brief(brief_text(DOCS))
    assert brief["changed"].keys() == {"focus"}
    assert settle_brief(brief, passages(), DOCS) == (None, set(), set())


def test_a_focus_that_matches_nothing_is_a_clear_error():
    with pytest.raises(ValueError, match="No passage matches the brief's Focus"):
        settle_brief(load_brief("Focus: quantum physics"), passages(), DOCS)


def test_the_template_lists_every_heading_of_every_document():
    text = brief_text(DOCS)
    assert "<!-- archive/old.md -->\n- Appendix: archived 2024 rules" in text
    assert "  - Hotels" in text and "  - Expense claims" in text


def test_the_brief_file_is_never_overwritten_without_force(tmp_path):
    path = write_brief_file(tmp_path / "brief.md", DOCS)
    path.write_text("Who asks: me", encoding="utf-8")
    with pytest.raises(ValueError, match="--force"):
        write_brief_file(path, DOCS)
    write_brief_file(path, DOCS, force=True)
    assert "## Focus" in path.read_text(encoding="utf-8")


def docs_folder(tmp_path):
    folder = tmp_path / "docs"
    folder.mkdir()
    (folder / "travel.md").write_text(DOCS["travel.md"], encoding="utf-8")
    return folder


def test_golden_brief_writes_the_file_with_your_headings(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    docs_folder(tmp_path)
    cli.main(["golden", "brief", "--files", "docs"])
    text = (tmp_path / "golden-brief.md").read_text(encoding="utf-8")
    assert "  - Expense claims" in text and "--brief golden-brief.md" in capsys.readouterr().out


def test_golden_brief_show_prints_and_writes_nothing(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    docs_folder(tmp_path)
    cli.main(["golden", "brief", "--files", "docs", "--show"])
    assert "## Who asks" in capsys.readouterr().out
    assert not (tmp_path / "golden-brief.md").exists()


def test_golden_brief_keeps_an_existing_file_unless_force(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    docs_folder(tmp_path)
    (tmp_path / "mine.md").write_text("Who asks: me", encoding="utf-8")
    with pytest.raises(SystemExit, match="--force"):
        cli.main(["golden", "brief", "mine.md", "--files", "docs"])
    assert (tmp_path / "mine.md").read_text(encoding="utf-8") == "Who asks: me"
    cli.main(["golden", "brief", "mine.md", "--files", "docs", "--force"])
    assert "## Focus" in (tmp_path / "mine.md").read_text(encoding="utf-8")
