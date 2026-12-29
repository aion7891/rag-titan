"""Tests that the brief diagram of the docs shows what the brief code really does."""

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
SCRIPT = ROOT / "tools" / "diagrams" / "make_brief_flow.py"

# the source package on PyPI has the tests but not docs/ and tools/
pytestmark = pytest.mark.skipif(not SCRIPT.is_file(), reason="the docs are only in the repository")


def load_script(monkeypatch):
    """Import tools/diagrams/make_brief_flow.py (tools/ is not a package), beside its parts."""
    monkeypatch.syspath_prepend(str(SCRIPT.parent))
    spec = importlib.util.spec_from_file_location("make_brief_flow", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_brief_diagram_is_up_to_date(monkeypatch):
    """If this fails, the brief code changed: run python tools/diagrams/make_brief_flow.py."""
    monkeypatch.setattr(sys, "argv", ["make_brief_flow.py", "--check"])
    load_script(monkeypatch).main()


def test_the_diagram_shows_the_real_picks_of_the_brief(monkeypatch):
    tags, writer, topics = load_script(monkeypatch).brief_results()
    assert tags == [("equipment.md", "skip"), ("leave.md", "focus"), ("travel.md", "rest")]
    assert writer == ["- Who asks: New employees in their first month.",
                      "- Risks: Wrong deadlines and amounts of money."]
    assert topics == ["Salaries and bonuses", "Working from home"]
