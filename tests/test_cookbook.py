"""Tests that the evaluation cookbook downloads match what the evaluator really computes."""

import importlib.util
import re
import sys
from pathlib import Path

import pytest

from rag_titan import __version__

ROOT = Path(__file__).parent.parent
BUILD_SCRIPT = ROOT / "tools" / "cookbook" / "build_examples.py"
COOKBOOK = ROOT / "docs" / "cookbook"

# the source package on PyPI has the tests but not docs/ and tools/
pytestmark = pytest.mark.skipif(not BUILD_SCRIPT.is_file(),
                                reason="the cookbook is only in the repository")


def load_build_script():
    """Import tools/cookbook/build_examples.py (tools/ is not a package)."""
    spec = importlib.util.spec_from_file_location("build_examples", BUILD_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_cookbook_assets_are_up_to_date(monkeypatch, capsys):
    """If this fails, the evaluator or the sample changed: run
    `python tools/cookbook/build_examples.py` to build the assets again."""
    monkeypatch.setattr(sys, "argv", ["build_examples.py", "--check"])
    load_build_script().main()

    assert "Cookbook assets verified" in capsys.readouterr().out


def test_recipes_pin_the_current_version():
    """The recipes promise exact numbers for one version: update them with every release."""
    pinned = set()
    for page in COOKBOOK.glob("*.md"):
        pinned |= set(re.findall(r"rag-titan==([0-9.]+[0-9])", page.read_text(encoding="utf-8")))

    assert pinned == {__version__}


def test_recipe_summaries_match_the_expected_reports():
    """Every "Overall score" line quoted in a recipe is the real summary of a kit file."""
    build = load_build_script()
    real = {(build.DEST / "expected" / f"{name}-summary.txt").read_text(encoding="utf-8")
            .splitlines()[0] for name in build.scenarios()}
    quoted = set()
    for page in ("first-evaluation.md", "diagnose.md"):
        quoted |= set(re.findall(r"^Overall score: .+$", (COOKBOOK / page).read_text(
            encoding="utf-8"), re.M))

    assert quoted and quoted <= real


KIT = ROOT / "docs" / "assets" / "cookbook" / "weakness-map" / "expected"


def text_blocks(page):
    """The fenced ```text blocks of a Markdown page."""
    return re.findall(r"```text\n(.*?)\n```", page, re.S)


def test_the_weakness_recipe_quotes_only_lines_of_the_real_run():
    """Every output line shown in the recipe is a line the real command printed."""
    real = set((KIT / "run.txt").read_text(encoding="utf-8").split("\n"))
    page = (COOKBOOK / "weakness-map.md").read_text(encoding="utf-8")
    blocks = text_blocks(page)

    assert len(blocks) >= 3
    for block in blocks:
        for line in block.split("\n"):
            assert line == "..." or line in real, f"not in the real run: {line!r}"


def test_the_weakness_recipe_quotes_only_rows_of_the_real_report():
    """The tables and bullets shown from report.md are lines of the saved report."""
    real = set((KIT / "report.md").read_text(encoding="utf-8").split("\n"))
    page = (COOKBOOK / "weakness-map.md").read_text(encoding="utf-8")
    rows = [line for line in page.split("\n") if line.startswith(("| ", "- `f", "  - "))]
    quoted = [line for line in rows if line in real]

    assert len(quoted) >= 15                  # the funnel, weakest areas, slices, a failure
    assert "| Paris office | 40 | 0.05 | [0.01 to 0.17] |" in quoted


def test_the_noise_section_of_the_regressions_recipe_quotes_the_real_run():
    real = set((KIT / "run.txt").read_text(encoding="utf-8").split("\n"))
    page = (COOKBOOK / "regressions.md").read_text(encoding="utf-8")
    block = next(b for b in text_blocks(page)
                 if b.startswith("$ rag-titan evaluate --input data-small-wobble.json"))

    assert all(line in real for line in block.split("\n"))
    assert "Regressions against the baseline: none" in block
    assert "Moved, but within the noise of these questions: " in block


def test_the_weakness_kit_makes_the_same_data_every_time(tmp_path, monkeypatch):
    """Same questions and same logs on every run and machine: ties are broken by chunk order."""
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "make_data", KIT.parent / "make_data.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    documents, facts = module.write_documents()
    golden = module.write_golden(facts)

    first = module.run_pipeline(documents, golden)
    second = module.run_pipeline(documents, golden)
    assert first == second
    assert len(golden) == 222 and first["queries"][0]["id"] == "f0-0"


def test_the_any_rag_recipe_quotes_only_lines_of_the_real_run():
    """Every output line shown in "Evaluate your own RAG" is a line the real command printed."""
    real = set((ROOT / "docs/assets/cookbook/any-rag/expected/run.txt")
               .read_text(encoding="utf-8").split("\n"))
    blocks = text_blocks((COOKBOOK / "any-rag.md").read_text(encoding="utf-8"))

    assert len(blocks) >= 4
    for block in blocks:
        for line in block.split("\n"):
            assert line == "..." or line in real, f"not in the real run: {line!r}"


def test_the_any_rag_kit_scores_the_log_like_the_live_run():
    """The recipe says a log gets exactly the live score: the saved run must show it."""
    lines = (ROOT / "docs/assets/cookbook/any-rag/expected/run.txt").read_text(
        encoding="utf-8").split("\n")

    def result_after(command):
        start = next(i for i, line in enumerate(lines) if line.startswith(command))
        first = next(i for i in range(start, len(lines)) if lines[i].startswith("Overall "))
        end = next(i for i in range(first, len(lines)) if lines[i].startswith("Not checked"))
        return lines[first:end + 1]

    live = result_after("$ python evaluate_my_rag.py --top-k 3")
    logged = result_after("$ rag-titan evaluate --runs")
    assert live == logged and live[1].startswith("Task success 1.00")
