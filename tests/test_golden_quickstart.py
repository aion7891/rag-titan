"""Tests that the quick start of recipe 8 still replays its recorded run.

The terminal demos and the download replay real replies of gemma3:4b and qwen3:4b. If the
generator asks different prompts, the replies no longer match and these tests fail: record
the run again with Ollama, then redraw the demos and rebuild the zip.
"""

import importlib.util
import shutil
import sys
from pathlib import Path

import pytest

from rag_titan.evaluation import generate_golden
from rag_titan.llm import OllamaLLM

ROOT = Path(__file__).parent.parent
KIT = ROOT / "docs" / "assets" / "cookbook" / "generate"
KIT_SCRIPT = ROOT / "tools" / "cookbook" / "build_generate_kit.py"
CLOSED_PORT = "http://127.0.0.1:9"   # nothing listens: a missing reply fails at once

# the source package on PyPI has the tests but not docs/ and tools/
pytestmark = pytest.mark.skipif(not KIT_SCRIPT.is_file(),
                                reason="the cookbook is only in the repository")


def test_download_is_up_to_date(monkeypatch, capsys):
    """If this fails, run `python tools/cookbook/build_generate_kit.py`."""
    spec = importlib.util.spec_from_file_location("build_generate_kit", KIT_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(sys, "argv", ["build_generate_kit.py", "--check"])

    module.main()

    assert "up to date" in capsys.readouterr().out


def test_recorded_replies_replay_the_run(tmp_path, monkeypatch):
    """The Python quick start gives the golden set shown in the demos, without a model."""
    shutil.copytree(KIT / "documents", tmp_path / "docs")
    (tmp_path / ".rag_titan_eval").mkdir()
    shutil.copy(KIT / "recorded-replies.sqlite", tmp_path / ".rag_titan_eval" / "cache.sqlite")
    monkeypatch.chdir(tmp_path)

    result = generate_golden(files=["docs/"], size=12,
                             llm=OllamaLLM("gemma3:4b", host=CLOSED_PORT),
                             verifier=OllamaLLM("qwen3:4b", host=CLOSED_PORT), show=False)

    first = result["questions"][0]
    assert len(result["questions"]) == 8
    assert first["question"] == "How many hours do you have to report a lost laptop?"
    assert first["expected_evidence"][0]["quote"].endswith("within 24 hours.")
    assert (tmp_path / "golden.json").exists()
