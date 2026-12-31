"""Tests that the golden diagrams of the README and docs show recipe 8's real numbers.

golden-flow.svg (generate, check, judge, review, evaluate), judge-flow.svg (how one record
is judged), auto-flow.svg (evaluate --auto), score-flow.svg (golden score) and keys-flow.svg
(richer answer keys) replay the recorded runs, with no model. If the generator or the judge
changes, redraw them: python tools/diagrams/make_golden_flow.py, make_judge_flow.py,
make_auto_flow.py, make_score_flow.py and make_keys_flow.py.
"""

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
TOOLS = ROOT / "tools" / "diagrams"
KIT = ROOT / "docs" / "assets" / "cookbook" / "generate"

# the source package on PyPI has the tests but not docs/ and tools/
pytestmark = pytest.mark.skipif(not KIT.is_dir(), reason="the docs are only in the repository")


def load_script(monkeypatch, name):
    """Import a script of tools/diagrams (not a package), beside its parts."""
    monkeypatch.syspath_prepend(str(TOOLS))
    spec = importlib.util.spec_from_file_location(name, TOOLS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("name", ["make_golden_flow", "make_judge_flow", "make_auto_flow",
                                  "make_score_flow", "make_keys_flow"])
def test_the_golden_diagrams_are_up_to_date(monkeypatch, name):
    """If this fails, the generator or the judge changed: run the script to redraw it."""
    monkeypatch.setattr(sys, "argv", [f"{name}.py", "--check"])
    load_script(monkeypatch, name).main()


def test_the_flow_diagram_shows_the_real_generation_and_judge_numbers(monkeypatch):
    numbers = load_script(monkeypatch, "make_golden_flow").flow_numbers()
    assert numbers["documents"] == ["equipment.md", "leave.md", "travel.md"]
    assert (numbers["candidates"], numbers["dropped"], numbers["kept"]) == (32, 23, 8)
    assert (numbers["natural"], numbers["reworded"]) == (4, 4)
    assert numbers["drops"][0] == ("round trip", 10)               # sorted, most first
    assert sum(count for _, count in numbers["drops"]) == 23
    assert numbers["status"] == {"pass": 6, "fix": 2, "unsure": 0}
    assert "finance office" in numbers["missing"]


def test_the_judge_diagram_shows_who_decided_and_a_real_fix(monkeypatch):
    numbers = load_script(monkeypatch, "make_judge_flow").judge_numbers()
    assert numbers["decided"] == {"code": 22, "judges": 33, "adjudicator": 9, "unsure": 0}
    assert numbers["status"] == {"pass": 6, "fix": 2, "unsure": 0}
    assert numbers["question"].startswith("What steps must be taken")
    assert numbers["missing"] == "The requirement for finance office approval for trips abroad."


def test_the_one_command_diagram_shows_the_trust_line_evaluate_auto_prints(monkeypatch):
    numbers = load_script(monkeypatch, "make_auto_flow").auto_numbers()
    assert numbers["kept"] == 8 and numbers["used"] == 6
    assert numbers["notice"] == ("8 questions: 0 checked by a person, 6 passed the judge, 2 to "
                                 "fix, 0 unsure, 8 accepted by the generator; scored on 6 "
                                 "(level judged).")
    page = (ROOT / "docs" / "cookbook" / "generate-golden.md").read_text(encoding="utf-8")
    assert numbers["notice"] in page and numbers["notice"].split(":")[0] in (
        ROOT / "docs" / "cli.md").read_text(encoding="utf-8")


def test_both_images_move_but_stand_still_for_reduced_motion():
    for name in ("golden-flow.svg", "judge-flow.svg", "auto-flow.svg", "score-flow.svg",
                 "keys-flow.svg"):
        svg = (ROOT / "docs" / "assets" / "images" / name).read_text(encoding="utf-8")
        assert "@keyframes" in svg and "prefers-reduced-motion: reduce" in svg
        assert "<title" in svg and "<desc" in svg


def test_the_score_diagram_and_page_show_the_real_score(monkeypatch):
    numbers = load_script(monkeypatch, "make_score_flow").score_numbers()
    assert numbers["questions"] == 8 and numbers["score"] == 57 and numbers["passed"] == 6
    assert {letter: round(100 * part[1]) for letter, part in numbers["parts"].items()} == \
        {"C": 25, "S": 33, "V": 75, "E": 100, "R": 50}
    assert numbers["risks"] == {"Wrong deadlines": ["g-0007"], "amounts of money": []}
    assert (numbers["tune"], numbers["test"]) == (6, 3)
    page = (ROOT / "docs" / "golden-score.md").read_text(encoding="utf-8")
    assert "Golden set score: 57/100 (C 25 · S 33 · V 75 · E 100 · R 50)" in page
    demo = (ROOT / "docs" / "assets" / "images" / "eval-terminal" / "golden-score.svg")
    assert "Golden set score: 57/100" in demo.read_text(encoding="utf-8")


def test_the_keys_diagram_and_page_show_the_real_run(monkeypatch):
    numbers = load_script(monkeypatch, "make_keys_flow").keys_numbers()
    assert numbers["questions"] == 8
    assert (numbers["suggested"]["asked"], numbers["suggested"]["suggested"]) == (7, 7)
    assert numbers["sizes"] == {"short": 7, "long": 0, "crossing": 0, "none": 0}
    assert (numbers["distractors"]["asked"], numbers["distractors"]["found"]) == (7, 4)
    assert numbers["keys"] == ("24 hours", "one day", "48 hours")
    assert numbers["look_alike"] == ("When must you submit a leave request?",
                                     "Sick days do not count as leave.")
    assert numbers["above"] == 1.0
    assert numbers["failed"] == [("g-0004", "OVER_REFUSAL"), ("g-0005", "FALSE_ANSWER"),
                                 ("g-0008", "RETRIEVAL_MISS")]
    drafts = numbers["drafts"]
    assert (drafts["rewrites"], drafts["near_misses"]) == (0, 1)
    near = drafts["drafts"][0]["question"]
    page = (ROOT / "docs" / "golden-answer-keys.md").read_text(encoding="utf-8")
    assert near == "What steps must be taken prior to scheduling a personal journey?"
    assert near in page and "duplicate: g-0008" in str(drafts["dropped"])
    demo = ROOT / "docs" / "assets" / "images" / "eval-terminal" / "golden-keys.svg"
    assert "distractors added to 4 of 7 questions" in demo.read_text(encoding="utf-8")
