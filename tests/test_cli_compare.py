"""Tests for `rag-titan compare`."""

import json

import pytest
from test_analysis_compare import TOP_1, TOP_5

from rag_titan import cli


@pytest.fixture
def saved(tmp_path):
    for name, report in (("top1", TOP_1), ("top5", TOP_5)):
        (tmp_path / f"{name}.json").write_text(json.dumps(report), encoding="utf-8")
    return tmp_path


def test_compare_prints_the_table_with_the_file_names(saved, capsys):
    cli.main(["compare", str(saved / "top1.json"), str(saved / "top5.json")])
    out = capsys.readouterr().out
    assert "top1" in out.split("\n")[0] and "top5 better" in out


def test_names_and_output(saved, capsys):
    cli.main(["compare", str(saved / "top1.json"), str(saved / "top5.json"),
              "--names", "one", "five", "--output", str(saved / "comparison.json")])
    assert "five better" in capsys.readouterr().out
    saved_result = json.loads((saved / "comparison.json").read_text(encoding="utf-8"))
    assert saved_result["names"] == ["one", "five"]


def test_two_files_with_the_same_name_use_their_paths(saved, capsys):
    (saved / "other").mkdir()
    (saved / "other" / "top1.json").write_text(json.dumps(TOP_5), encoding="utf-8")
    cli.main(["compare", str(saved / "top1.json"), str(saved / "other" / "top1.json"),
              "--output", str(saved / "c.json")])
    names = json.loads((saved / "c.json").read_text(encoding="utf-8"))["names"]
    assert names == [str(saved / "top1.json"), str(saved / "other" / "top1.json")]


def test_a_missing_report_is_a_clear_message(saved):
    with pytest.raises(SystemExit) as error:
        cli.main(["compare", str(saved / "top1.json"), str(saved / "nope.json")])
    assert "rag-titan compare: Report file not found" in str(error.value)
