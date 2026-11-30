"""Tests for `rag-titan evaluate --runs` (a log file, no live system)."""

import json

import pytest
from test_adapter_logs import RENAME, logged, write_log
from test_evaluate_any import DOCUMENTS, RECORDS

from rag_titan import cli
from rag_titan.cli_evaluate_runs import rename_map


@pytest.fixture
def project(tmp_path):
    (tmp_path / "docs").mkdir()
    for name, text in DOCUMENTS.items():
        (tmp_path / "docs" / name).write_text(text, encoding="utf-8")
    (tmp_path / "golden.json").write_text(json.dumps(RECORDS), encoding="utf-8")
    write_log(tmp_path / "logs.jsonl", logged("reverse_rerank"))
    return tmp_path


def args_for(project, *extra):
    pairs = [f"{source}={target}" for source, target in RENAME.items()]
    return ["evaluate", "--runs", str(project / "logs.jsonl"), "--golden",
            str(project / "golden.json"), "--files", str(project / "docs"), "--k", "5",
            "--output", str(project / "report.json"), "--rename", *pairs, *extra]


def test_a_log_is_scored_and_both_reports_are_saved(project, capsys):
    cli.main(args_for(project))
    out = capsys.readouterr().out
    report = json.loads((project / "report.json").read_text(encoding="utf-8"))

    assert report["analysis"]["codes"] == {"RERANK_DROP": 30}
    assert "Reports saved: " in out and "RERANK_DROP: 30" in out
    assert "## Failed questions by cause" in (project / "report.md").read_text(encoding="utf-8")


def test_a_baseline_and_fail_on_regression_work_on_logs(project, capsys):
    write_log(project / "good.jsonl", logged("healthy"))
    good = args_for(project)
    good[2] = str(project / "good.jsonl")
    good[good.index("--output") + 1] = str(project / "base.json")
    cli.main(good)
    with pytest.raises(SystemExit) as error:
        cli.main(args_for(project, "--baseline", str(project / "base.json"),
                          "--fail-on-regression"))
    assert error.value.code == 1
    assert "Regressions against the baseline: " in capsys.readouterr().out


@pytest.mark.parametrize("extra, words", [
    (["--questions", "q.json"], "cannot be combined"),
    (["--fail-on-regression"], "--fail-on-regression needs --baseline"),
])
def test_options_that_do_not_go_together_are_refused(project, extra, words):
    with pytest.raises(SystemExit) as error:
        cli.main(args_for(project, *extra))
    assert words in str(error.value)


def test_runs_needs_golden_and_a_bad_log_is_a_message_not_a_traceback(project):
    with pytest.raises(SystemExit) as error:
        cli.main(["evaluate", "--runs", str(project / "logs.jsonl")])
    assert "--runs needs --golden" in str(error.value)
    with pytest.raises(SystemExit) as error:
        cli.main(args_for(project)[:-len(RENAME) - 1])           # without --rename
    assert "unknown fields" in str(error.value) and "rename" in str(error.value)


def test_rename_pairs_are_read_and_bad_ones_refused():
    assert rename_map(["query=question", "response=answer"]) == \
        {"query": "question", "response": "answer"}
    assert rename_map(None) == {}
    for bad in (["query"], ["=answer"], ["query="]):
        with pytest.raises(SystemExit, match="FROM=TO"):
            rename_map(bad)
