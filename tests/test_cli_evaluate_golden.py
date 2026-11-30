"""Tests for `rag-titan evaluate --golden` (fake models, no Ollama)."""

import json

import pytest
from test_cli_evaluate import fake_parts

import rag_titan.app as app
import rag_titan.evaluation.end_to_end as end_to_end
from rag_titan import cli
from rag_titan.cli_evaluate_golden import output_path
from rag_titan.generation import GroundedGenerator
from rag_titan.llm import BaseLLM

GOLDEN = [
    {"id": "q1", "question": "leave days", "expected_evidence": ["20 leave days every year"],
     "expected_answer": "20 leave days", "required_facts": ["20"], "answerable": True,
     "validated": True, "task_type": "fact"},
    {"id": "q2", "question": "remote work", "expected_evidence": ["Remote work needs a laptop"],
     "expected_answer": "a laptop", "required_facts": ["laptop"], "answerable": True,
     "task_type": "fact"},
    {"id": "q3", "question": "salary", "answerable": False, "task_type": "unanswerable"},
]


class AnswerLLM(BaseLLM):
    """Answers every question with the same text."""

    def __init__(self, answer):
        super().__init__("answer-fake")
        self.answer = answer

    def chat(self, messages, tools=None):
        return {"content": self.answer, "tool_calls": [], "message": {"role": "assistant"}}


@pytest.fixture
def project(tmp_path, monkeypatch):
    """Two documents, a golden file, and fakes instead of Ollama."""
    monkeypatch.setattr(end_to_end, "build_rag_parts", fake_parts)
    monkeypatch.setattr(app, "build_rag_parts", fake_parts)
    (tmp_path / "hr.md").write_text("You get 20 leave days every year.", encoding="utf-8")
    (tmp_path / "it.md").write_text("Remote work needs a laptop.", encoding="utf-8")
    (tmp_path / "golden.json").write_text(json.dumps(GOLDEN), encoding="utf-8")
    return tmp_path


def args_for(project, *extra):
    return ["evaluate", "--files", str(project / "hr.md"), str(project / "it.md"),
            "--golden", str(project / "golden.json"), "--k", "3", "--output",
            str(project / "report.json"), *extra]


def test_golden_runs_every_stage_and_saves_both_reports_with_the_analysis(project, capsys):
    cli.main(args_for(project))
    out = capsys.readouterr().out

    report = json.loads((project / "report.json").read_text(encoding="utf-8"))
    assert report["analysis"]["questions"]["total"] == 3
    assert report["embedding"]["vector_count"] > 0          # the embedding stage was scored too
    assert f"Reports saved: {project / 'report.json'} and {project / 'report.md'}" in out
    assert "Task success" in out and "Where answers are lost" in out
    markdown = (project / "report.md").read_text(encoding="utf-8")
    assert "## Failed questions by cause" in markdown and "## Confidence" in markdown


def test_the_fake_answer_is_diagnosed_question_by_question(project, capsys):
    cli.main(args_for(project))
    report = json.loads((project / "report.json").read_text(encoding="utf-8"))
    codes = {item["id"]: item["code"] for item in report["analysis"]["failures"]}
    assert codes == {"q1": "WRONG_ANSWER", "q2": "WRONG_ANSWER", "q3": "FALSE_ANSWER"}
    assert "Only 1 of 3 golden questions were checked by a person" in capsys.readouterr().out


def test_several_setups_get_a_report_each_and_a_comparison(project, capsys):
    cli.main(args_for(project, "--chunker", "word", "sentence"))
    out = capsys.readouterr().out

    assert (project / "report-simple-word.json").is_file()
    assert (project / "report-simple-sentence.json").is_file()
    assert "=== simple + word ===" in out and "=== simple + sentence ===" in out
    assert "Setups compared" in out


def test_a_baseline_marks_what_got_worse_and_fail_on_regression_exits_1(project, capsys,
                                                                       monkeypatch):
    def right_parts(settings, rag_type=None):
        parts = fake_parts(settings, rag_type)
        parts["generator"] = GroundedGenerator(AnswerLLM("20 leave days and a laptop"))
        return parts

    monkeypatch.setattr(app, "build_rag_parts", right_parts)
    cli.main(args_for(project, "--output", str(project / "base.json")))
    monkeypatch.setattr(app, "build_rag_parts", fake_parts)

    with pytest.raises(SystemExit) as error:
        cli.main(args_for(project, "--baseline", str(project / "base.json"),
                          "--fail-on-regression"))
    assert error.value.code == 1
    out = capsys.readouterr().out
    assert "Regressions against the baseline: " in out and "end_to_end" in out


def test_the_same_run_against_its_own_baseline_is_clean(project, capsys):
    cli.main(args_for(project, "--output", str(project / "base.json")))
    cli.main(args_for(project, "--baseline", str(project / "base.json"),
                      "--fail-on-regression"))
    assert "Regressions against the baseline: none" in capsys.readouterr().out


@pytest.mark.parametrize("extra, message", [
    (["--questions", "q.json"], "give --golden or --questions, not both"),
    (["--retrieval-only"], "drop --retrieval-only"),
    (["--fail-on-regression"], "--fail-on-regression needs --baseline"),
    (["--baseline", "b.json", "--chunker", "word", "sentence"], "--baseline compares one setup"),
])
def test_options_that_do_not_go_together_are_refused(project, extra, message):
    with pytest.raises(SystemExit) as error:
        cli.main(args_for(project, *extra))
    assert message in str(error.value)


def test_golden_without_files_is_refused():
    with pytest.raises(SystemExit) as error:
        cli.main(["evaluate", "--golden", "golden.json"])
    assert "--golden needs --files (or --input)" in str(error.value)


def test_a_missing_golden_file_is_a_clear_message_not_a_traceback(project):
    with pytest.raises(SystemExit) as error:
        cli.main(["evaluate", "--files", str(project / "hr.md"), "--golden", "nope.json"])
    assert "Golden questions file not found" in str(error.value)


def test_golden_with_input_adds_the_analysis_to_the_logged_data(project, rag_dataset, capsys):
    data = project / "data.json"
    data.write_text(json.dumps(rag_dataset), encoding="utf-8")
    golden = [{"id": query["id"], "question": "?", "task_type": "fact"}
              for query in rag_dataset["queries"]]
    (project / "g2.json").write_text(json.dumps(golden), encoding="utf-8")

    cli.main(["evaluate", "--input", str(data), "--golden", str(project / "g2.json"),
              "--output", str(project / "out.json"), "--k", "3"])
    out = capsys.readouterr().out
    assert "Overall score: " in out and "Task success" in out
    report = json.loads((project / "out.json").read_text(encoding="utf-8"))
    assert "analysis" in report


def test_the_old_ways_of_running_evaluate_are_unchanged(project, capsys):
    (project / "q.json").write_text(json.dumps([
        {"id": "q1", "question": "leave days", "required_evidence_ids": ["hr.md"]}]),
        encoding="utf-8")
    cli.main(["evaluate", "--files", str(project / "hr.md"), "--questions",
              str(project / "q.json")])
    assert capsys.readouterr().out.startswith("End-to-end report: 1 questions")


def test_output_paths_get_the_setup_name_only_for_several_setups():
    assert str(output_path("out/r.json", "simple", many=False)) == "out/r.json"
    assert str(output_path("out/r.json", "adaptive + Word/2", many=True)) == \
        "out/r-adaptive-word-2.json"
    assert str(output_path("r", "simple", many=True)) == "r-simple.json"
