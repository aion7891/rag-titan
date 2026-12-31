"""Tests for `rag-titan golden score FILE`: the report as text or JSON, and wrong uses."""

import json

import pytest

import rag_titan.config as config
from rag_titan import cli
from rag_titan.cli_golden_score import score_line

QUOTE = "Employees get 25 days of annual leave."


def record(number, task_type="fact", **extra):
    """A small golden record checked by a person."""
    base = {"id": f"q{number}", "question": f"Question {number} about annual leave days?",
            "expected_answer": QUOTE, "expected_evidence": [QUOTE], "required_facts": ["25"],
            "task_type": task_type, "validated": True}
    base.update(extra)
    return base


@pytest.fixture
def folder(tmp_path, monkeypatch):
    """golden.json, docs/hr.md and a brief with two risks, in the working folder."""
    monkeypatch.setattr(config, "load_dotenv", None)
    monkeypatch.chdir(tmp_path)
    records = [record(n) for n in range(5)] + [record(9, "numeric", validated=False)]
    (tmp_path / "golden.json").write_text(json.dumps(records), encoding="utf-8")
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "hr.md").write_text(f"# Leave\n\n{QUOTE}\n", encoding="utf-8")
    (tmp_path / "brief.md").write_text("## Risks\n- wrong leave days\n- parking fines\n",
                                       encoding="utf-8")
    return tmp_path


def test_the_report_shows_every_part_readiness_and_advice(folder, capsys):
    cli.main(["golden", "score", "golden.json", "--files", "docs", "--brief", "brief.md",
              "--weights", "V=2"])
    out = capsys.readouterr().out
    assert out.startswith("Golden set score: ") and "golden.json, 6 questions" in out
    for line in ("C capabilities", "S scenarios", "V trusted", "E evidence", "R risks"):
        assert line in out
    assert "1 of 2 risks have a question" in out and "not checked" not in out
    assert "  V trusted" in out and "      2  5/6 judged pass" in out
    assert "Stage readiness" in out and "unanswerable  missing" in out
    assert '- add questions for the risks "parking fines"' in out


def test_json_has_the_same_report(folder, capsys):
    cli.main(["golden", "score", "golden.json", "--json"])
    report = json.loads(capsys.readouterr().out)
    assert report["questions"] == 6 and report["parts"]["R"]["score"] is None
    assert report["parts"]["E"]["detail"].endswith("(documents not given: quotes not checked)")


def test_a_moved_quote_lowers_the_evidence_part_with_files(folder, capsys):
    (folder / "docs" / "hr.md").write_text("Employees get 30 days of annual leave.\n",
                                           encoding="utf-8")
    cli.main(["golden", "score", "golden.json", "--files", "docs", "--json"])
    assert json.loads(capsys.readouterr().out)["parts"]["E"]["score"] == 0.0


def test_the_score_line_names_every_part_and_the_command(folder):
    line = score_line("golden.json", ["docs"], "brief.md")
    assert line.startswith("Golden set score: ") and "R 50" in line
    assert line.endswith("Details: rag-titan golden score golden.json --files docs "
                         "--brief brief.md")
    (folder / "empty.json").write_text("[]", encoding="utf-8")
    assert score_line("empty.json") == "" and score_line("missing.json") == ""


@pytest.mark.parametrize("extra, words", [
    ([], "give the golden file"),
    (["golden.json", "--size", "5"], "drop --size"),
    (["golden.json", "--questions", "q.txt"], "drop --questions"),
    (["golden.json", "--weights", "V2"], "must look like V=2"),
    (["golden.json", "--weights", "X=1"], "unknown part"),
    (["missing.json"], "not found"),
    (["golden.json", "--brief", "nope.md"], "brief file not found"),
])
def test_wrong_uses_are_clear_messages(folder, extra, words):
    with pytest.raises(SystemExit) as error:
        cli.main(["golden", "score", *extra])
    assert words in str(error.value) and str(error.value).startswith("rag-titan golden")


def test_weights_and_json_need_golden_score(folder):
    for extra in (["--weights", "V=2"], ["--json"]):
        with pytest.raises(SystemExit) as error:
            cli.main(["golden", "review", "golden.json", *extra])
        assert "go with rag-titan golden score FILE" in str(error.value)
