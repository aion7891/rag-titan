"""Tests for `rag-titan golden judge FILE` and `--check` (scripted judges, no real model)."""

import json

import pytest
from judge_fakes import scripted
from test_judge_run import project  # noqa: F401  (the fixture)

import rag_titan.cli_golden_judge as judge_cli
import rag_titan.config as config
from rag_titan import cli


@pytest.fixture
def judges(monkeypatch):
    """Scripted judges in place of the models of the settings; returns what was chosen."""
    monkeypatch.setattr(config, "load_dotenv", None)
    chosen, log = [], []

    def fake_models(settings, choices):
        chosen.append(choices)
        return {"judge": scripted("a", log), "reviewer": scripted("b", log),
                "adjudicator": scripted("c", log)}
    monkeypatch.setattr(judge_cli, "role_models", fake_models)
    return chosen


def test_judge_writes_the_verdicts_and_check_finds_them_up_to_date(project, judges,  # noqa: F811
                                                                    capsys):
    path, _ = project
    cli.main(["golden", "judge", "golden.json", "--files", "docs", "--workspace", "ws"])
    out = capsys.readouterr().out
    assert "Golden judge: 2 records (2 judged now, 0 unchanged)" in out
    assert "pass 1 · fix 1 · unsure 0" in out
    assert out.index("Golden judge:") < out.index("Golden set score:")
    assert json.loads(path.read_text(encoding="utf-8"))[0]["validation"]["judge"]["status"] \
        == "pass"
    cli.main(["golden", "judge", "golden.json", "--check"])
    checked = capsys.readouterr().out
    assert "all 2 verdicts are up to date" in checked and "score" not in checked
    assert judges[0] == {"judge": (None, None), "reviewer": (None, None),
                         "adjudicator": (None, None)}


def test_check_fails_with_the_records_to_judge_again(project, judges):  # noqa: F811
    path, _ = project
    cli.main(["golden", "judge", "golden.json", "--files", "docs", "--workspace", "ws"])
    saved = json.loads(path.read_text(encoding="utf-8"))
    saved[0]["question"] = "Something else?"
    path.write_text(json.dumps(saved), encoding="utf-8")
    with pytest.raises(SystemExit) as error:
        cli.main(["golden", "judge", "golden.json", "--check"])
    assert "1 of 2 verdicts are not up to date" in str(error.value)
    assert "g-0001: changed since judged" in str(error.value)


def test_roles_and_only_reach_the_judge(project, judges, monkeypatch):  # noqa: F811
    seen = []
    monkeypatch.setattr(judge_cli, "judge_golden",
                        lambda golden, **options: seen.append(options) or
                        {"summary": {"stopped": None}})
    cli.main(["golden", "judge", "golden.json", "--files", "docs", "--reviewer-provider",
              "anthropic", "--adjudicator-model", "qwen3:4b", "--only", "fix,unsure",
              "--max-calls", "50", "--brief", "brief.md"])
    assert judges[0]["reviewer"] == ("anthropic", None)
    assert judges[0]["adjudicator"] == (None, "qwen3:4b")
    assert seen[0]["only"] == "fix,unsure" and seen[0]["max_calls"] == 50
    assert seen[0]["brief"] == "brief.md" and seen[0]["files"] == ["docs"]


def test_a_stopped_run_says_to_run_it_again(project, judges):  # noqa: F811
    with pytest.raises(SystemExit) as error:
        cli.main(["golden", "judge", "golden.json", "--files", "docs", "--max-calls", "0",
                  "--workspace", "ws"])
    assert "stopped before the end; run the same command again" in str(error.value)


@pytest.mark.parametrize("extra, words", [
    (["judge"], "give the golden file"),
    (["judge", "golden.json"], "give --files"),
    (["judge", "golden.json", "--files", "docs", "--size", "5"], "drop --size"),
    (["judge", "golden.json", "--check", "--judge-model", "x"], "drop the model options"),
    (["judge", "golden.json", "--files", "docs", "--only", "maybe"], "only takes pass"),
    (["judge", "golden.json", "--check"], "No golden.judge.json next to"),
    (["review", "golden.json", "--reviewer-model", "x"],
     "--reviewer-model go with rag-titan golden judge FILE"),
    (["--files", "docs", "--size", "5", "--only", "fix"], "--only go with"),
])
def test_wrong_uses_are_clear_messages(project, judges, extra, words):  # noqa: F811
    with pytest.raises(SystemExit) as error:
        cli.main(["golden", *extra])
    assert words in str(error.value)
