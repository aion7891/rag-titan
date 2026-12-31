"""Tests for `rag-titan golden suggest FILE` and `golden review --by NAME`."""

import json

import pytest

import rag_titan.cli_golden_suggest as suggest_cli
from rag_titan import cli
from rag_titan.llm import FunctionLLM

REPLY = json.dumps({"variants": {"24 hours": ["one day"]}, "forbidden_claims": ["48 hours"]})


@pytest.fixture
def golden(tmp_path, monkeypatch):
    """A golden file of two answerable questions, in a fresh working folder."""
    monkeypatch.chdir(tmp_path)
    records = [{"id": f"g{n}", "question": f"How soon must laptop {n} be reported?",
                "expected_answer": "Within 24 hours.", "required_facts": ["24 hours"]}
               for n in (1, 2)]
    path = tmp_path / "golden.json"
    path.write_text(json.dumps(records), encoding="utf-8")
    return path


@pytest.fixture
def chosen(monkeypatch):
    """Use a fake model; return the (provider, model) choices the command asked for."""
    asked = []

    def fake_models(settings, choices):
        asked.append(choices)
        return {"judge": FunctionLLM(lambda messages: REPLY, model="fake")}
    monkeypatch.setattr(suggest_cli, "role_models", fake_models)
    return asked


def test_suggest_saves_suggestions_and_says_how_to_accept_them(golden, chosen, capsys):
    cli.main(["golden", "suggest", str(golden), "--judge-model", "qwen3:4b"])
    out = capsys.readouterr().out
    assert "answer keys suggested for 2 of 2 questions (0 with nothing" in out
    assert f"rag-titan golden review {golden}" in out
    assert chosen == [{"judge": (None, "qwen3:4b")}]
    assert all("suggested" in item for item in json.loads(golden.read_text(encoding="utf-8")))
    assert (golden.parent / ".rag_titan_eval" / "cache.sqlite").exists()

    cli.main(["golden", "suggest", str(golden)])
    assert "no question to ask about" in capsys.readouterr().out
    cli.main(["golden", "suggest", str(golden), "--ids", "g2", "--force"])
    assert "for 1 of 1 question (" in capsys.readouterr().out


def test_a_cloud_model_is_named_before_it_is_asked(golden, chosen, monkeypatch, capsys):
    monkeypatch.setattr(suggest_cli, "is_cloud", lambda llm: True)
    cli.main(["golden", "suggest", str(golden)])
    assert "runs on another computer" in capsys.readouterr().out.splitlines()[0]


def test_a_stopped_run_prints_what_it_did_then_stops(golden, chosen, capsys):
    with pytest.raises(SystemExit, match="stopped before the end: the limit of model calls"):
        cli.main(["golden", "suggest", str(golden), "--max-calls", "1"])
    assert "suggested for 1 of 1 question" in capsys.readouterr().out


@pytest.mark.parametrize("extra, message", [
    ([], "give the golden file"),
    (["FILE", "--files", "docs"], "drop --files"),
    (["FILE", "--only", "fix"], "drop --only"),
    (["FILE", "--reviewer-model", "x"], "drop --reviewer-model"),
    (["FILE", "--from-risks"], "--from-risks go with rag-titan golden critical"),
    (["FILE", "--ids", "g9"], "No question with the id 'g9'"),
    (["FILE", "--by", "Asha"], "--by goes with rag-titan golden review"),
])
def test_wrong_options_stop_with_a_clear_message(golden, chosen, extra, message):
    extra = [str(golden) if item == "FILE" else item for item in extra]
    with pytest.raises(SystemExit, match=message):
        cli.main(["golden", "suggest", *extra])


def test_ids_still_go_with_critical_only_among_the_other_actions(golden):
    with pytest.raises(SystemExit, match="--ids go with rag-titan golden critical"):
        cli.main(["golden", "score", str(golden), "--ids", "g1"])


def test_review_keeps_the_name_from_by_or_the_variable(golden, monkeypatch):
    import rag_titan.cli_golden_review as review_cli
    names = []
    monkeypatch.setattr(review_cli, "review_golden", lambda path, by: names.append(by))
    monkeypatch.setenv("RAG_TITAN_REVIEWER", "Ravi")
    cli.main(["golden", "review", str(golden)])
    cli.main(["golden", "review", str(golden), "--by", "Asha"])
    monkeypatch.delenv("RAG_TITAN_REVIEWER")
    cli.main(["golden", "review", str(golden)])
    assert names == ["Ravi", "Asha", None]
    with pytest.raises(SystemExit, match="one line of at most 80"):
        cli.main(["golden", "review", str(golden), "--by", "a" * 81])
