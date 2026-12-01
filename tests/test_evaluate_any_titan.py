"""evaluate_any() with a rag-titan pipeline: every stage, the same as evaluate_stages()."""

import json
import time

import pytest
from test_cli_evaluate import fake_parts
from test_cli_evaluate_golden import GOLDEN

import rag_titan.app as app
from rag_titan import RAGTitan
from rag_titan.evaluation import evaluate_any


@pytest.fixture
def files(tmp_path, monkeypatch):
    """Two small documents, fake models, and a frozen clock so timings are equal."""
    monkeypatch.setattr(app, "build_rag_parts", fake_parts)
    monkeypatch.setattr(time, "perf_counter", lambda: 0.0)
    (tmp_path / "hr.md").write_text("You get 20 leave days every year.", encoding="utf-8")
    (tmp_path / "it.md").write_text("Remote work needs a laptop.", encoding="utf-8")
    return [str(tmp_path / "hr.md"), str(tmp_path / "it.md")]


def test_a_rag_titan_pipeline_gives_the_same_report_as_evaluate_stages(files):
    report = evaluate_any(RAGTitan(), GOLDEN, files=files, show=False)
    stages = RAGTitan().evaluate_stages(files, GOLDEN, include_embeddings=True, show=False)

    extra = {"analysis", "errors", "warnings"}
    assert {k: v for k, v in report.items() if k not in extra} == stages
    assert "embedding" in report and "chunking" in report


def test_a_rag_titan_pipeline_keeps_the_chunking_check(files):
    report = evaluate_any(RAGTitan(), GOLDEN, files=files, show=False)
    assert "chunking" not in report["analysis"]["coarser"]
    json.dumps(report)


def test_a_rag_titan_pipeline_needs_files(files):
    with pytest.raises(ValueError, match="needs files="):
        evaluate_any(RAGTitan(), GOLDEN, documents={"hr.md": "x"}, show=False)
    with pytest.raises(ValueError, match="needs files="):
        evaluate_any(RAGTitan(), GOLDEN, show=False)


def test_the_summary_is_printed_unless_show_is_false(files, capsys):
    evaluate_any(RAGTitan(), GOLDEN, files=files)
    assert "Task success" in capsys.readouterr().out
    evaluate_any(RAGTitan(), GOLDEN, files=files, show=False)
    assert capsys.readouterr().out == ""
