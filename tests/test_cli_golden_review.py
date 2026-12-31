"""Tests for `rag-titan golden review FILE` and `rag-titan golden audit FILE`."""

import json

import pytest
from test_golden_audit import records

from rag_titan import cli


@pytest.fixture
def golden(tmp_path):
    path = tmp_path / "golden.json"
    path.write_text(json.dumps(records()), encoding="utf-8")
    return path


def typing(monkeypatch, *lines):
    queue = list(lines)
    monkeypatch.setattr("builtins.input", lambda prompt="": queue.pop(0) if queue else "q")


def test_review_asks_in_the_terminal_and_saves(golden, monkeypatch, capsys):
    typing(monkeypatch, "c", "w", "wrong year")
    cli.main(["golden", "review", str(golden)])
    out = capsys.readouterr().out
    assert "[1/62] g-0" in out and "Reviewed: 1 correct, 0 edited, 1 wrong" in out
    saved = json.loads(golden.read_text(encoding="utf-8"))
    assert saved[0]["validated"] is True and saved[1]["id"] == "g-2"


def test_audit_takes_size_and_seed(golden, monkeypatch, capsys):
    typing(monkeypatch, *["c"] * 5)
    cli.main(["golden", "audit", str(golden), "--size", "5", "--seed", "3"])
    out = capsys.readouterr().out
    assert "[5/5]" in out and "Audit: 5 checked, 0 wrong" in out and "Not accepted" in out


@pytest.mark.parametrize("extra, words", [
    (["review"], "give the golden file"),
    (["review", "g.json", "--questions", "q.txt"], "works on a golden file alone"),
    (["review", "g.json", "--size", "5"], "for a sample use rag-titan golden audit"),
    (["audit", "missing.json"], "Golden questions file not found"),
])
def test_wrong_uses_are_clear_messages(extra, words):
    with pytest.raises(SystemExit) as error:
        cli.main(["golden", *extra])
    assert words in str(error.value)


def test_audit_passes_size_seed_and_the_default_size(golden, monkeypatch):
    import rag_titan.cli_golden_review as review_cli
    calls = []
    monkeypatch.delenv("RAG_TITAN_REVIEWER", raising=False)
    monkeypatch.setattr(review_cli, "audit_golden", lambda path, **options: calls.append(options))
    cli.main(["golden", "audit", str(golden), "--seed", "7"])
    cli.main(["golden", "audit", str(golden), "--size", "30", "--by", "Asha"])
    assert calls == [{"size": 100, "seed": 7, "by": None},
                     {"size": 30, "seed": 0, "by": "Asha"}]
