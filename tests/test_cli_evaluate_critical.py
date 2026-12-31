"""Tests for `rag-titan evaluate --fail-on-critical` (fake models, no Ollama)."""

import json

import pytest
from test_adapter_logs import logged, write_log
from test_cli_evaluate import fake_parts
from test_cli_evaluate_golden import GOLDEN, AnswerLLM, args_for, project  # noqa: F401
from test_cli_evaluate_runs import args_for as runs_args
from test_evaluate_any import DOCUMENTS, RECORDS

import rag_titan.app as app
from rag_titan import cli
from rag_titan.cli_evaluate_auto import run_evaluate_auto
from rag_titan.generation import GroundedGenerator


@pytest.fixture
def right_answers(monkeypatch):
    """A generator that answers q1 and q2 right (q3, unanswerable, is then answered wrongly)."""
    def right_parts(settings, rag_type=None):
        parts = fake_parts(settings, rag_type)
        parts["generator"] = GroundedGenerator(AnswerLLM("20 leave days and a laptop"))
        return parts
    monkeypatch.setattr(app, "build_rag_parts", right_parts)


def mark(project, *ids):  # noqa: F811
    records = [{**record, "critical": record["id"] in ids} for record in GOLDEN]
    (project / "golden.json").write_text(json.dumps(records), encoding="utf-8")


def test_a_passing_critical_question_lets_the_release_go(project, right_answers,  # noqa: F811
                                                          capsys):
    mark(project, "q1")
    cli.main(args_for(project, "--fail-on-critical"))
    assert "Critical questions: 1 of 1 passed" in capsys.readouterr().out
    report = json.loads((project / "report.json").read_text(encoding="utf-8"))
    assert report["analysis"]["critical"]["passed"] == ["q1"]


def test_a_failed_critical_question_exits_1_and_is_named(project, right_answers,  # noqa: F811
                                                          capsys):
    mark(project, "q1", "q3")
    with pytest.raises(SystemExit) as error:
        cli.main(args_for(project, "--fail-on-critical"))
    assert error.value.code == 1
    out = capsys.readouterr().out
    assert "Critical questions: 1 of 2 passed, 1 block the release" in out
    assert "  q3: failed (FALSE_ANSWER)" in out


def test_without_the_option_the_gate_is_shown_but_does_not_fail(project, capsys):  # noqa: F811
    mark(project, "q2")
    cli.main(args_for(project))
    assert "  q2: failed (WRONG_ANSWER)" in capsys.readouterr().out


def test_nothing_marked_or_no_golden_is_refused_before_any_model_call(project):  # noqa: F811
    with pytest.raises(SystemExit) as error:
        cli.main(args_for(project, "--fail-on-critical"))
    assert "no golden question is marked critical" in str(error.value)
    assert not (project / "report.json").exists()
    with pytest.raises(SystemExit) as error:
        cli.main(["evaluate", "--files", str(project / "hr.md"), "--questions", "q.json",
                  "--fail-on-critical"])
    assert "--fail-on-critical needs --golden or --auto" in str(error.value)


class Args:
    """The options run_evaluate_auto reads, for a golden file that exists."""

    def __init__(self, project):  # noqa: F811
        self.files, self.golden = [str(project / "hr.md")], str(project / "golden.json")
        self.regenerate = self.judge = self.fail_on_critical = False
        self.require_validated = None


def test_auto_stops_on_a_critical_question_it_would_leave_out(project, capsys):  # noqa: F811
    mark(project, "q2")             # q2 is not validated: below the "auto" level
    with pytest.raises(SystemExit) as error:
        run_evaluate_auto(Args(project), [])
    assert "critical questions not checked enough to score with: q2 (not checked)" \
        in str(error.value)


def test_input_data_is_gated_too_and_a_question_not_asked_blocks(project, rag_dataset,  # noqa: F811
                                                                  capsys):
    data = project / "data.json"
    data.write_text(json.dumps(rag_dataset), encoding="utf-8")
    golden = [{"id": query["id"], "question": "?"} for query in rag_dataset["queries"]]
    golden.append({"id": "extra", "question": "Not in the data?", "critical": True})
    (project / "g2.json").write_text(json.dumps(golden), encoding="utf-8")
    with pytest.raises(SystemExit) as error:
        cli.main(["evaluate", "--input", str(data), "--golden", str(project / "g2.json"),
                  "--output", str(project / "out.json"), "--k", "3", "--fail-on-critical"])
    assert error.value.code == 1
    assert "  extra: not asked" in capsys.readouterr().out


def test_logged_runs_are_gated_too(tmp_path, capsys):
    (tmp_path / "docs").mkdir()
    for name, text in DOCUMENTS.items():
        (tmp_path / "docs" / name).write_text(text, encoding="utf-8")
    records = [{**record, "critical": number == 0} for number, record in enumerate(RECORDS)]
    (tmp_path / "golden.json").write_text(json.dumps(records), encoding="utf-8")
    write_log(tmp_path / "logs.jsonl", logged("reverse_rerank"))
    with pytest.raises(SystemExit) as error:
        cli.main(runs_args(tmp_path, "--fail-on-critical"))
    assert error.value.code == 1
    assert f"  {RECORDS[0]['id']}: failed (RERANK_DROP)" in capsys.readouterr().out
