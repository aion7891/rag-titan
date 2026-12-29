"""Tests for check_verdicts() (`golden judge --check`): out-of-date verdicts, with no model."""

import json

import pytest
from judge_fakes import DOCS, record
from test_judge_run import judge, project  # noqa: F401  (the fixture)

from rag_titan.evaluation.judge import check_verdicts, code_checks
from rag_titan.evaluation.judge.results import verdict_key

UP_TO_DATE = {"checked": 2, "problems": []}


def edit(path, change):
    """Load the golden file, change it, save it."""
    saved = json.loads(path.read_text(encoding="utf-8"))
    change(saved)
    path.write_text(json.dumps(saved), encoding="utf-8")


def test_a_fresh_verdict_file_is_up_to_date_with_no_model(project):  # noqa: F811
    path, log = project
    judge(path, log)
    log.clear()
    assert check_verdicts(str(path)) == UP_TO_DATE                # files from golden.judge.json
    assert check_verdicts(str(path), files=["docs"]) == UP_TO_DATE
    assert log == []


def test_an_edited_record_is_out_of_date(project):  # noqa: F811
    path, log = project
    judge(path, log)
    edit(path, lambda saved: saved[1].update(required_facts=["30 days"]))
    problems = check_verdicts(str(path))["problems"]
    assert [item["id"] for item in problems] == ["g-0002"]
    assert "changed since judged" in problems[0]["problem"]


def test_a_changed_document_is_out_of_date(project):  # noqa: F811
    path, log = project
    judge(path, log)
    it = path.parent / "docs" / "it.md"
    it.write_text(it.read_text(encoding="utf-8").replace("one day", "two days"),
                  encoding="utf-8")
    assert len(check_verdicts(str(path))["problems"]) == 2


def test_a_hand_set_status_and_a_new_record_are_caught(project):  # noqa: F811
    path, log = project
    judge(path, log)

    def tamper(saved):
        saved[1]["validation"]["judge"]["status"] = "pass"
        saved.append({**saved[0], "id": "g-0009"})
    edit(path, tamper)
    problems = {item["id"]: item["problem"] for item in check_verdicts(str(path))["problems"]}
    assert problems == {"g-0002": "its judge block in the golden file does not match "
                                  "golden.judge.json", "g-0009": "not judged yet"}


def test_the_brief_counts(project):  # noqa: F811
    path, log = project
    brief = path.parent / "brief.md"
    brief.write_text("## Purpose\nCheck the laptop rules for leavers.\n", encoding="utf-8")
    judge(path, log, brief=str(brief))
    assert check_verdicts(str(path)) == UP_TO_DATE                # the file it names
    brief.write_text("## Purpose\nCheck the travel rules.\n", encoding="utf-8")
    assert len(check_verdicts(str(path))["problems"]) == 2


def test_a_brief_given_as_text_must_be_given_again(project):  # noqa: F811
    path, log = project
    text = "## Purpose\nCheck the laptop rules for leavers.\n"
    judge(path, log, brief=text)
    with pytest.raises(ValueError, match="brief given as text"):
        check_verdicts(str(path))
    assert check_verdicts(str(path), brief=text) == UP_TO_DATE


def test_no_verdict_file_says_what_to_run(project):  # noqa: F811
    path, _ = project
    with pytest.raises(ValueError, match="No golden.judge.json next to"):
        check_verdicts(str(path), files=["docs"])


def test_a_broken_verdict_file_is_a_clear_error(project):  # noqa: F811
    path, log = project
    (path.parent / "golden.judge.json").write_text('{"version": 9, "records": {}}')
    with pytest.raises(ValueError, match="not a golden judge file of version 1"):
        check_verdicts(str(path), files=["docs"])
    with pytest.raises(ValueError, match="not a golden judge file"):
        judge(path, log)


def test_the_key_covers_every_part_a_verdict_depends_on():
    item, code = record(), code_checks(record(), DOCS)
    parts = (item, "the message", code, {"hash": "brief-1"}, {"judge": "a", "reviewer": "b"})
    other_code = {**code, "checks": {**code["checks"], "correctness": {"outcome": "fail"}}}
    changed = [(record(conflicting_evidence=["x"]),) + parts[1:],
               parts[:1] + ("another message",) + parts[2:],
               parts[:2] + (other_code,) + parts[3:],
               parts[:3] + ({"hash": "brief-2"},) + parts[4:],
               parts[:4] + ({"judge": "a", "reviewer": "c"},)]
    keys = {verdict_key(*parts)} | {verdict_key(*change) for change in changed}
    assert len(keys) == 6 and verdict_key(*parts) == verdict_key(*parts)
