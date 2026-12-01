"""
Compatibility snapshot: the evaluation numbers of the shipped example data must not change.

The upgrade of the evaluation adds analysis on top of the stage evaluators; it must
never move a score people already rely on. This test scores every data file shipped
in the repository and compares the full reports with tests/fixtures/eval_snapshot.json.

If a change is meant to alter a score, rebuild the snapshot and review the diff:
    UPDATE_EVAL_SNAPSHOT=1 python -m pytest tests/test_eval_compat.py
"""

import json
import math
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

# Python 3.12 made sum() of floats more exact: older versions differ in the last bit
# (about 1e-16). A real change of a score is far bigger than this.
REL_TOL = 1e-9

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
        assert_same(results["reports"][name], saved["reports"][name], name)
    assert_same(results["golden_checks"], saved["golden_checks"], "golden_checks")


def assert_same(now, before, path):
    """Equal structure, texts and counts; floats equal up to the last-bit noise of REL_TOL."""
    if isinstance(before, dict):
        assert isinstance(now, dict) and set(now) == set(before), f"{path}: keys changed"
        for key in before:
            assert_same(now[key], before[key], f"{path}.{key}")
    elif isinstance(before, list):
        assert isinstance(now, list) and len(now) == len(before), f"{path}: length changed"
        for number, (item, old) in enumerate(zip(now, before)):
            assert_same(item, old, f"{path}[{number}]")
    elif isinstance(before, float) and isinstance(now, (int, float)) and not isinstance(now, bool):
        assert math.isclose(now, before, rel_tol=REL_TOL, abs_tol=1e-12), \
            f"{path} changed: {before} -> {now}"
    else:
        assert now == before, f"{path} changed: {before!r} -> {now!r}"


def test_the_comparison_ignores_last_bit_noise_but_not_a_real_change():
    assert_same({"a": [0.3783526059500429]}, {"a": [0.37835260595004294]}, "x")
    for changed in ({"a": [0.3784]}, {"a": [1]}, {"a": ["text"]}, {"b": [0.37]}, {"a": []}):
        with pytest.raises(AssertionError):
            assert_same(changed, {"a": [0.3783526059500429]}, "x")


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
