"""
Compatibility snapshot: the evaluation numbers of the shipped example data must not change.

The upgrade of the evaluation adds analysis on top of the stage evaluators; it must
never move a score people already rely on. This test scores every data file shipped
in the repository and compares the full reports with tests/fixtures/eval_snapshot.json.

If a change is meant to alter a score, rebuild the snapshot and review the diff:
    UPDATE_EVAL_SNAPSHOT=1 python -m pytest tests/test_eval_compat.py
"""

import json
import os
from pathlib import Path

import pytest

from rag_titan.evaluation import RAGEvaluator, check_golden
from rag_titan.evaluation.reports import to_markdown

ROOT = Path(__file__).parent.parent
SNAPSHOT = Path(__file__).parent / "fixtures" / "eval_snapshot.json"
COOKBOOK = ROOT / "docs" / "assets" / "cookbook"

# the source package on PyPI has the tests but not examples/ and docs/
pytestmark = pytest.mark.skipif(not COOKBOOK.is_dir(),
                                reason="the example data is only in the repository")

DATA_FILES = {
    "cookbook-sample": (COOKBOOK / "sample.json", 3),
    "cookbook-missed-evidence": (COOKBOOK / "missed-evidence.json", 3),
    "cookbook-missing-labels": (COOKBOOK / "missing-labels.json", 3),
    "cookbook-wrong-answer": (COOKBOOK / "wrong-answer.json", 3),
    "cookbook-your-rag-full": (COOKBOOK / "your-rag" / "full-data.json", 3),
    "examples-sample": (ROOT / "examples" / "rag_evaluation_sample.json", 3),
}

GOLDEN_FILES = {
    "cookbook-golden": (COOKBOOK / "golden.json", {"handbook.md": COOKBOOK / "handbook.md"}),
    "your-rag-golden": (COOKBOOK / "your-rag" / "golden.json", None),
    "examples-golden": (ROOT / "examples" / "golden_questions.json", None),
    "examples-multihop": (ROOT / "examples" / "multihop_questions.json", None),
}


def current_results():
    """Score every data file and check every golden file, as plain JSON values."""
    results = {"reports": {}, "golden_checks": {}, "markdown": {}}
    for name, (path, k) in DATA_FILES.items():
        data = json.loads(path.read_text(encoding="utf-8"))
        report = RAGEvaluator(k=k).evaluate(**data)
        results["reports"][name] = json.loads(json.dumps(report))
        results["markdown"][name] = to_markdown(report, generated="2026-01-01T00:00:00+00:00")
    for name, (path, files) in GOLDEN_FILES.items():
        documents = None
        if files:
            documents = {doc: file.read_text(encoding="utf-8") for doc, file in files.items()}
        results["golden_checks"][name] = check_golden(str(path), documents)
    return json.loads(json.dumps(results))


def test_scores_and_golden_checks_match_the_snapshot():
    results = current_results()
    if os.environ.get("UPDATE_EVAL_SNAPSHOT") == "1":
        SNAPSHOT.write_text(json.dumps(results, indent=1, sort_keys=True) + "\n",
                            encoding="utf-8")
    saved = json.loads(SNAPSHOT.read_text(encoding="utf-8"))

    assert set(results["reports"]) == set(saved["reports"])
    for name in saved["reports"]:
        assert results["reports"][name] == saved["reports"][name], f"report {name} changed"
    assert results["golden_checks"] == saved["golden_checks"]


def test_reports_without_an_analysis_render_exactly_as_before():
    """The Markdown report of every shipped data file is the one 0.15.3 wrote."""
    saved = json.loads(SNAPSHOT.read_text(encoding="utf-8"))["markdown"]
    for name, (path, k) in DATA_FILES.items():
        report = RAGEvaluator(k=k).evaluate(**json.loads(path.read_text(encoding="utf-8")))
        text = to_markdown(report, generated="2026-01-01T00:00:00+00:00")
        assert text == saved[name], f"markdown of {name} changed"


def test_every_shipped_data_file_is_in_the_snapshot():
    """A new data file must be added to DATA_FILES, so it is protected too."""
    saved = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    assert len(saved["reports"]) == len(DATA_FILES) >= 6


def test_the_snapshot_has_real_scores_not_empty_reports():
    saved = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    for name, report in saved["reports"].items():
        assert report["scorecard"], name
