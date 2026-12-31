"""Tests for `rag-titan golden from-report FILE --report REPORT --files docs/`."""

import json

import pytest
from generate_fakes import DOCUMENTS, Models
from test_golden_from_report import REPORT, records

import rag_titan.cli_golden_from_report as from_report_cli
from rag_titan import cli, config
from rag_titan.cli_golden_from_report import from_report_lines
from rag_titan.evaluation import load_golden
from rag_titan.evaluation.runtime import ModelUnavailable
from rag_titan.llm import FunctionLLM


@pytest.fixture
def folder(tmp_path, monkeypatch):
    """golden.json, a report and docs/ in a fresh working folder; the models are fakes."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(config, "load_dotenv", None)
    (tmp_path / "docs").mkdir()
    for name, text in DOCUMENTS.items():
        (tmp_path / "docs" / name).write_text(text, encoding="utf-8")
    (tmp_path / "golden.json").write_text(json.dumps(records()), encoding="utf-8")
    (tmp_path / "report.json").write_text(json.dumps(REPORT), encoding="utf-8")
    models, asked = Models(), []
    monkeypatch.setattr(from_report_cli, "build_llm", lambda settings: models.writer)

    def verifier(settings, provider, model):
        asked.append((provider, model))
        return models.verifier
    monkeypatch.setattr(from_report_cli, "build_verifier_llm", verifier)
    return tmp_path, models, asked


COMMAND = ["golden", "from-report", "golden.json", "--report", "report.json", "--files", "docs"]


def test_drafts_are_written_and_the_review_is_named(folder, capsys):
    tmp_path, _, asked = folder
    cli.main([*COMMAND, "--verifier-model", "qwen3:4b", "--workspace", "ws"])
    out = capsys.readouterr().out
    assert "5 failed questions, 1 used: 1 rewrite and 1 near miss written." in out
    assert "1 not in the golden file" in out and "3 skipped" in out
    assert "rag-titan golden review golden.from-report.json" in out
    assert asked == [(None, "qwen3:4b")]
    assert [d["id"] for d in load_golden(tmp_path / "golden.from-report.json")] == [
        "g1-rewrite", "g1-near-miss"]


def test_the_report_and_files_are_needed_and_other_options_refused(folder):
    with pytest.raises(SystemExit, match="give the golden file, --report and --files"):
        cli.main(["golden", "from-report", "golden.json", "--files", "docs"])
    with pytest.raises(SystemExit, match="give the golden file, --report and --files"):
        cli.main(["golden", "from-report", "golden.json", "--report", "report.json"])
    with pytest.raises(SystemExit, match="drop --size"):
        cli.main([*COMMAND, "--size", "3"])
    with pytest.raises(SystemExit, match="--report goes with"):
        cli.main(["golden", "score", "golden.json", "--report", "report.json"])
    with pytest.raises(SystemExit, match="Report not found"):
        cli.main(["golden", "from-report", "golden.json", "--report", "no.json", "--files",
                  "docs"])


def test_a_stopped_run_exits_with_the_reason(folder, capsys):
    _, models, _ = folder

    def down(messages):
        raise ModelUnavailable("Ollama is not running")
    models.writer = FunctionLLM(down, model="writer-model")
    with pytest.raises(SystemExit, match="stopped before the end"):
        cli.main(COMMAND)
    out = capsys.readouterr().out
    assert "5 failed questions, 0 used" in out and "No draft passed" not in out


def test_the_lines_of_a_report_without_failures_and_of_drops():
    assert from_report_lines({"failed": 0}) == [
        "golden from-report: the report has no failed question: nothing to write."]
    result = {"failed": 1, "asked": 1, "rewrites": 0, "near_misses": 2, "unknown": 0,
              "skipped": 0, "dropped": [("g1", "round trip: no")] * 4, "drafts": [{}, {}],
              "path": "g.from-report.json"}
    lines = from_report_lines(result)
    assert lines[0].endswith("0 rewrites and 2 near misses written.")
    nothing = from_report_lines({**result, "drafts": [], "dropped": [], "path": None})
    assert nothing[-1] == "No draft passed the checks: nothing was written."
    assert lines.count("  dropped a draft of g1: round trip: no") == 3
    assert "Drafts: g.from-report.json (the dropped ones and why: " \
           "g.from-report.candidates.jsonl)" in lines
