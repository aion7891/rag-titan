"""Tests for require_validated: True, "batch", "judged", "auto" and False, in Python and the CLI."""

import json

import pytest
from test_build_dataset import build
from test_cli_evaluate_runs import args_for, project  # noqa: F401  (the fixture)

from rag_titan import cli
from rag_titan.evaluation.dataset import check_reviewed
from rag_titan.evaluation.trust import (
    AUTO_MIN,
    MAX_BATCH_ERROR,
    check_level,
    is_trusted,
    record_fingerprint,
)
from rag_titan.evaluation.verify.confidence import ACCEPT_AT

KINDS = {
    "person": {"validated": True},
    "auto high": {"validation": {"method": "auto", "confidence": 0.95}},
    "auto at the line": {"validation": {"method": "auto", "confidence": 0.9}},
    "auto low": {"validation": {"method": "auto", "confidence": 0.85}},
    "auto bool": {"validation": {"method": "auto", "confidence": True}},
    "batch good": {"validation": {"method": "batch", "batch": "b1", "error_upper": 0.08}},
    "batch bad": {"validation": {"method": "batch", "batch": "b1", "error_upper": 0.2}},
    "batch no bound": {"validation": {"method": "batch", "batch": "b1"}},
    "nothing": {},
    "odd validation": {"validation": "auto"},
    "judge pass": {"validation": {"judge": {"status": "pass", "record": "THIS"}}},
    "judge pass, then changed": {"validation": {"judge": {"status": "pass", "record": "old"}}},
    "judge fix": {"validation": {"judge": {"status": "fix", "record": "THIS"}}},
    "judge unsure": {"validation": {"judge": {"status": "unsure", "record": "THIS"}}},
    "judge pass, auto low": {"validation": {"method": "auto", "confidence": 0.85,
                                            "judge": {"status": "pass", "record": "THIS"}}},
    "odd judge": {"validation": {"judge": "pass"}},
}
# kind -> the levels that accept it
ACCEPTED = {"person": {True, "batch", "judged", "auto"}, "auto high": {"auto"},
            "auto at the line": {"auto"}, "batch good": {"batch", "judged", "auto"},
            "judge pass": {"judged", "auto"}, "judge pass, auto low": {"judged", "auto"}}


def question(kind, record_id="q1"):
    """A question of the kind; "THIS" becomes the fingerprint of the question itself."""
    record = json.loads(json.dumps({"id": record_id, "question": "?", **KINDS[kind]}))
    judge = record.get("validation", {}).get("judge") if isinstance(record.get("validation"),
                                                                    dict) else None
    if isinstance(judge, dict) and judge["record"] == "THIS":
        judge["record"] = record_fingerprint(record)
    return record


@pytest.mark.parametrize("kind", KINDS)
def test_each_level_accepts_exactly_what_it_promises(kind):
    record = question(kind)
    for level in (True, "batch", "judged", "auto"):
        assert is_trusted(record, level) == (level in ACCEPTED.get(kind, set())), level
    assert is_trusted(record, False)


def test_the_lines_match_the_generator_and_the_audit():
    assert AUTO_MIN == ACCEPT_AT and MAX_BATCH_ERROR == 0.10


@pytest.mark.parametrize("value", [1, 0, "yes", "Auto", "Judged", None, ["auto"]])
def test_a_wrong_level_is_a_clear_error(value):
    with pytest.raises(ValueError, match="require_validated must be True, False, \"batch\""):
        check_level(value)
    with pytest.raises(ValueError, match="require_validated must be"):   # even if all are fine
        check_reviewed([{"id": "q1", "question": "?", "validated": True}], value)


def test_the_messages_say_what_each_question_lacks():
    golden = [{"id": f"g{n}", **KINDS["auto low"]} for n in range(12)] + [
        {"id": "h1", **KINDS["batch bad"]}, {"id": "h2"}]
    with pytest.raises(ValueError) as error:
        check_reviewed(golden, "auto")
    words = str(error.value)
    assert "require_validated='auto': g0 (auto confidence 0.85)" in words
    assert "and 4 more" in words and "pass a looser require_validated" in words
    assert "g9 (" in words and "g10" not in words              # the first 10 are named
    with pytest.raises(ValueError, match=r"h1 \(batch error up to 20%\), h2 \(not checked\)"):
        check_reviewed(golden[12:], "batch")
    with pytest.raises(ValueError, match="not reviewed yet: h1, h2. Check them and set"):
        check_reviewed(golden[12:], True)


def test_the_messages_say_what_the_judge_found():
    golden = [question("judge fix", "j1"), question("judge pass, then changed", "j2"),
              question("judge unsure", "j3"), question("judge pass", "j4")]
    with pytest.raises(ValueError) as error:
        check_reviewed(golden, "judged")
    assert "j1 (judge said fix), j2 (changed since judged), j3 (judge said unsure)." \
        in str(error.value)
    assert check_reviewed(golden[3:], "judged") == golden[3:]


def test_the_defaults_are_unchanged_and_auto_opens_build_dataset():
    from test_build_dataset import GOLDEN
    golden = [dict(GOLDEN[0], validated=False, **KINDS["auto high"]), GOLDEN[1]]
    with pytest.raises(ValueError, match="not reviewed yet: q1"):
        build(golden=golden)                                  # default True
    assert build(golden=golden, require_validated="auto")["queries"][0]["id"] == "q1"
    with pytest.raises(ValueError, match="'batch': q1 \\(auto confidence 0.95\\)"):
        build(golden=golden, require_validated="batch")


def test_the_cli_refuses_unchecked_questions_on_request(project):  # noqa: F811
    with pytest.raises(SystemExit) as error:
        cli.main(args_for(project, "--require-validated", "auto"))
    assert "not checked enough for require_validated='auto'" in str(error.value)
    with pytest.raises(SystemExit) as error:
        cli.main(args_for(project, "--require-validated", "yes"))
    assert "not reviewed yet" in str(error.value)


def test_the_cli_golden_mode_checks_before_running_anything(tmp_path):
    golden = tmp_path / "golden.json"
    golden.write_text(json.dumps([{"id": "q1", "question": "Leave days?"},
                                  {"id": "q2", "question": "Meal allowance?",
                                   **KINDS["auto high"]}]), encoding="utf-8")
    with pytest.raises(SystemExit) as error:
        cli.main(["evaluate", "--files", str(tmp_path / "missing.md"), "--golden", str(golden),
                  "--require-validated", "batch"])
    assert "q1 (not checked), q2 (auto confidence 0.95)" in str(error.value)
    with pytest.raises(SystemExit) as error:
        cli.main(["evaluate", "--files", str(tmp_path / "missing.md"), "--golden", str(golden),
                  "--require-validated", "judged"])
    assert "require_validated='judged': q1 (not checked)" in str(error.value)


@pytest.mark.parametrize("extra, words", [
    (["--input", "data.json", "--golden", "g.json"], "with --input the labels come from"),
    (["--files", "a.md", "--questions", "q.json"], "--require-validated needs --golden"),
])
def test_the_cli_refuses_it_where_it_means_nothing(extra, words):
    with pytest.raises(SystemExit) as error:
        cli.main(["evaluate", *extra, "--require-validated", "auto"])
    assert words in str(error.value)
