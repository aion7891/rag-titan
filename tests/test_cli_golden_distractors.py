"""Tests for `rag-titan golden distractors FILE --files docs/`."""

import json

import pytest
from test_golden_distractors import DOCS, checker, records

import rag_titan.cli_golden_distractors as distractors_cli
from rag_titan import cli
from rag_titan.cli_golden_distractors import distractors_lines
from rag_titan.evaluation import load_golden
from rag_titan.evaluation.runtime import ModelUnavailable
from rag_titan.llm import FunctionLLM


@pytest.fixture
def folder(tmp_path, monkeypatch):
    """golden.json and a docs/ folder in a fresh working folder."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "docs").mkdir()
    for name, text in DOCS.items():
        (tmp_path / "docs" / name).write_text(text, encoding="utf-8")
    (tmp_path / "golden.json").write_text(json.dumps(records()), encoding="utf-8")
    return tmp_path


@pytest.fixture
def chosen(monkeypatch):
    """Use the scripted checker; return the (provider, model) choices the command asked for."""
    asked, model = [], {"llm": checker()}

    def fake_models(settings, choices):
        asked.append(choices)
        return {"judge": model["llm"]}
    monkeypatch.setattr(distractors_cli, "role_models", fake_models)
    return asked, model


def test_distractors_are_saved_and_the_score_is_named(folder, chosen, capsys):
    cli.main(["golden", "distractors", "golden.json", "--files", "docs", "--judge-model",
              "qwen3:4b", "--workspace", "ws"])
    out = capsys.readouterr().out
    assert "distractors added to 1 of 1 question (0 with none found" in out
    assert "1 other passage seems to answer too (not saved)" in out
    assert "gold_above_distractors" in out
    assert chosen[0] == [{"judge": (None, "qwen3:4b")}]
    assert len(load_golden(folder / "golden.json")[0]["related_evidence"]) == 2
    assert (folder / "ws" / "cache.sqlite").exists()
    cli.main(["golden", "distractors", "golden.json", "--files", "docs", "--ids", "g1"])
    assert "no question to check" in capsys.readouterr().out


def test_ids_choose_the_questions(folder, chosen):
    other = {**records()[0], "id": "g4", "question": "When is a lost laptop reported?"}
    (folder / "golden.json").write_text(json.dumps([*records(), other]), encoding="utf-8")
    cli.main(["golden", "distractors", "golden.json", "--files", "docs", "--ids", "g4"])
    first, *_, last = load_golden(folder / "golden.json")
    assert "related_evidence" not in first and last["related_evidence"]


def test_files_are_needed_and_other_options_are_refused(folder, chosen):
    with pytest.raises(SystemExit, match="give --files"):
        cli.main(["golden", "distractors", "golden.json"])
    with pytest.raises(SystemExit, match="give the golden file"):
        cli.main(["golden", "distractors", "--files", "docs"])
    with pytest.raises(SystemExit, match="drop --size"):
        cli.main(["golden", "distractors", "golden.json", "--files", "docs", "--size", "5"])
    with pytest.raises(SystemExit, match="--by goes with"):
        cli.main(["golden", "distractors", "golden.json", "--files", "docs", "--by", "Asha"])
    with pytest.raises(SystemExit, match="'g9'"):
        cli.main(["golden", "distractors", "golden.json", "--files", "docs", "--ids", "g9"])
    assert chosen[0]


def test_a_stopped_run_says_how_to_go_on(folder, chosen, capsys):
    def down(messages):
        raise ModelUnavailable("Ollama is not running")
    chosen[1]["llm"] = FunctionLLM(down, model="fake")
    with pytest.raises(SystemExit, match="run the same command again"):
        cli.main(["golden", "distractors", "golden.json", "--files", "docs"])


def test_the_lines_name_skipped_and_unusable_questions():
    result = {"asked": 2, "found": 0, "nothing": 1, "unusable": 1, "answering": 0,
              "unplaced": 1, "stopped": False, "path": "golden.json"}
    lines = distractors_lines(result)
    assert lines[0].startswith("golden distractors: distractors added to 0 of 2 questions "
                               "(1 with none found, 1 unusable reply)")
    assert lines[1] == "1 skipped: their evidence is not in --files."
    assert len(lines) == 2
