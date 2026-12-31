"""Tests for `rag-titan golden --size N --judge`: write a golden set, then judge it (no model)."""

import json

import pytest
from generate_fakes import DOCUMENTS, Models
from judge_fakes import scripted

import rag_titan.cli_golden_generate as cli_generate
import rag_titan.cli_golden_judge as judge_cli
import rag_titan.config as config
from rag_titan import cli


@pytest.fixture
def project(tmp_path, monkeypatch):
    """Documents in docs/, scripted writer and checker, scripted judges; returns the choices."""
    monkeypatch.setattr(config, "load_dotenv", None)
    models, chosen = Models(), []
    monkeypatch.setattr(cli_generate, "build_llm", lambda settings: models.writer)
    monkeypatch.setattr(cli_generate, "build_verifier_llm",
                        lambda settings, provider, model: models.verifier)

    def fake_models(settings, choices):
        chosen.append(choices)
        return {role: scripted(role, []) for role in ("judge", "reviewer", "adjudicator")}
    monkeypatch.setattr(judge_cli, "role_models", fake_models)
    (tmp_path / "docs").mkdir()
    for name, text in DOCUMENTS.items():
        (tmp_path / "docs" / name).write_text(text, encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    return tmp_path, chosen


def generate(*extra):
    cli.main(["golden", "--files", "docs", "--size", "4", "--workspace", "ws", *extra])


def test_the_new_set_is_written_then_judged(project, capsys):
    folder, chosen = project
    generate("--judge", "--reviewer-model", "qwen3:4b")
    out = capsys.readouterr().out
    assert out.index("Golden set:") < out.index("Golden judge:") < out.index("Golden set score:")
    assert out.count("Golden set score:") == 1                    # once, after the judge
    assert "Details: rag-titan golden score golden.json --files docs" in out
    records = json.loads((folder / "golden.json").read_text(encoding="utf-8"))
    assert records and all(r["validation"]["judge"]["status"] in ("pass", "fix", "unsure")
                           for r in records)
    assert (folder / "golden.judge.json").is_file()
    assert chosen == [{"judge": (None, None), "reviewer": (None, "qwen3:4b"),
                       "adjudicator": (None, None)}]


def test_an_existing_golden_file_is_kept_and_the_new_one_is_judged(project, capsys):
    folder, _ = project
    (folder / "golden.json").write_text("[]\n", encoding="utf-8")
    generate("--judge")
    assert (folder / "golden.json").read_text(encoding="utf-8") == "[]\n"
    records = json.loads((folder / "golden-v2.json").read_text(encoding="utf-8"))
    assert all("judge" in r["validation"] for r in records)
    assert (folder / "golden-v2.judge.json").is_file()


def test_without_judge_nothing_is_judged(project, capsys):
    folder, chosen = project
    generate()
    assert chosen == [] and not (folder / "golden.judge.json").exists()
    assert "Golden set score:" in capsys.readouterr().out         # V is 0: nothing judged


def test_a_judge_that_stops_says_how_to_go_on_without_writing_a_new_set(project, monkeypatch):
    monkeypatch.setattr(judge_cli, "judge_golden",
                        lambda path, **options: {"summary": {"stopped": "max_calls"}})
    with pytest.raises(SystemExit) as error:
        generate("--judge")
    assert "go on with: rag-titan golden judge golden.json --files docs" in str(error.value)


@pytest.mark.parametrize("extra, words", [
    (["--files", "docs", "--judge"], "--judge goes with --size"),
    (["--files", "docs", "--questions", "q.txt", "--verify", "--judge"],
     "--judge goes with --size"),
    (["review", "golden.json", "--judge"], "golden review: drop --judge"),
    (["audit", "golden.json", "--size", "4", "--judge"], "golden audit: drop --judge"),
    (["--files", "docs", "--size", "4", "--judge", "--only", "fix"], "drop --only"),
    (["--files", "docs", "--size", "4", "--judge", "--check"], "drop --check"),
    (["judge", "golden.json", "--files", "docs", "--judge"], "drop --judge"),
    (["--files", "docs", "--size", "4", "--reviewer-model", "x"],
     "--reviewer-model go with rag-titan golden judge FILE"),
])
def test_wrong_uses_are_clear_messages(project, extra, words):
    folder, chosen = project
    with pytest.raises(SystemExit) as error:
        cli.main(["golden", *extra])
    assert words in str(error.value)
    assert chosen == [] and not (folder / "golden.json").exists()
