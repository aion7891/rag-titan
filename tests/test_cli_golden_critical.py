"""Tests for `rag-titan golden critical FILE` (no model)."""

import json

import pytest

import rag_titan.config as config
from rag_titan import cli

RECORDS = [
    {"id": "q1", "question": "How long do refunds take?", "expected_answer": "14 days.",
     "expected_evidence": ["Refunds take 14 days."], "required_facts": ["14 days"]},
    {"id": "q2", "question": "How many leave days?", "expected_answer": "25 days.",
     "expected_evidence": ["25 days."], "required_facts": ["25"]},
]


@pytest.fixture
def folder(tmp_path, monkeypatch):
    """golden.json and a brief with two risks in the working folder."""
    monkeypatch.setattr(config, "load_dotenv", None)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "golden.json").write_text(json.dumps(RECORDS), encoding="utf-8")
    (tmp_path / "brief.md").write_text("## Risks\n- refund days\n- parking fines\n",
                                       encoding="utf-8")
    return tmp_path


def saved(folder):
    return [r["id"] for r in json.loads((folder / "golden.json").read_text(encoding="utf-8"))
            if r.get("critical")]


def test_mark_list_and_unmark(folder, capsys):
    cli.main(["golden", "critical", "golden.json", "--ids", "q2"])
    out = capsys.readouterr().out
    assert "Marked 1 questions in golden.json; 1 are critical now." in out
    assert "--golden golden.json --fail-on-critical" in out and saved(folder) == ["q2"]
    cli.main(["golden", "critical", "golden.json"])
    assert capsys.readouterr().out == ("1 of 2 questions are critical.\n"
                                       "  q2: How many leave days?\n")
    cli.main(["golden", "critical", "golden.json", "--unmark"])
    assert "Unmarked 1 questions" in capsys.readouterr().out and saved(folder) == []


def test_from_risks_says_which_risk_marked_what(folder, capsys):
    cli.main(["golden", "critical", "golden.json", "--from-risks", "--brief", "brief.md"])
    out = capsys.readouterr().out
    assert '  risk "refund days": q1' in out
    assert '  risk "parking fines": no question covers it' in out
    assert saved(folder) == ["q1"]


@pytest.mark.parametrize("extra, words", [
    ([], "give the golden file"),
    (["golden.json", "--ids", "q9"], "no golden question with the id q9"),
    (["golden.json", "--from-risks"], "--from-risks and --brief go together"),
    (["golden.json", "--brief", "brief.md"], "--from-risks and --brief go together"),
    (["golden.json", "--ids", "q1", "--size", "3"], "drop --size"),
    (["missing.json", "--ids", "q1"], "not found"),
])
def test_wrong_uses_are_clear_messages(folder, extra, words):
    with pytest.raises(SystemExit) as error:
        cli.main(["golden", "critical", *extra])
    assert words in str(error.value)
    assert saved(folder) == []


def test_critical_options_need_golden_critical(folder):
    for extra in (["--ids", "q1"], ["--from-risks"], ["--unmark"]):
        with pytest.raises(SystemExit) as error:
            cli.main(["golden", "score", "golden.json", *extra])
        assert "go with rag-titan golden critical FILE" in str(error.value)
