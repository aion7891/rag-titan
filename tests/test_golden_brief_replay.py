"""Tests that the brief demo of the docs still replays its recorded run, with no model.

docs/golden-brief.md shows a real run: gemma3:4b writes and qwen3:4b checks recipe 8's set
with golden-brief.md, then gemma4:latest and gemma3:4b judge it with the same brief. The
replies are in recorded-replies.sqlite. If a prompt changes, the replies no longer match and
these tests fail: run tools/diagrams/record_golden_replies.py (Ollama), then redraw.
"""

import json
import re
import shutil
from pathlib import Path

import pytest
from fake_ollama import fake_ollama  # noqa: F401  (the fixture)

import rag_titan.config as config
from rag_titan.evaluation import generate_golden, judge_golden
from rag_titan.llm import OllamaLLM

ROOT = Path(__file__).parent.parent
KIT = ROOT / "docs" / "assets" / "cookbook" / "generate"
PAGE = ROOT / "docs" / "golden-brief.md"

# the source package on PyPI has the tests but not docs/
pytestmark = pytest.mark.skipif(not KIT.is_dir(), reason="the cookbook is only in the repository")


@pytest.fixture
def briefed(tmp_path, monkeypatch, fake_ollama, capsys):  # noqa: F811
    """The brief run, replayed: returns (generator's summary, golden records, judge result)."""
    shutil.copytree(KIT / "documents", tmp_path / "docs")
    shutil.copy(KIT / "golden-brief.md", tmp_path)
    (tmp_path / ".rag_titan_eval").mkdir()
    shutil.copy(KIT / "recorded-replies.sqlite", tmp_path / ".rag_titan_eval" / "cache.sqlite")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(config, "load_dotenv", None)
    fake_ollama.replies["/api/tags"] = (200, (KIT / "recorded-models.json").read_text())
    fake_ollama.reply = (503, '{"error": "not recorded"}')     # any chat call fails
    host = fake_ollama.address
    generate_golden(files=["docs/"], size=12, brief="golden-brief.md",
                    llm=OllamaLLM("gemma3:4b", host=host),
                    verifier=OllamaLLM("qwen3:4b", host=host))
    printed = capsys.readouterr().out
    judged = judge_golden("golden.json", files=["docs/"], brief="golden-brief.md", show=False,
                          judge=OllamaLLM("gemma4:latest", host=host),
                          reviewer=OllamaLLM("gemma3:4b", host=host))
    assert [r for r in fake_ollama.requests if r.get("method") != "GET"] == []   # no model
    records = json.loads((tmp_path / "golden.json").read_text(encoding="utf-8"))
    return printed, records, judged


def test_the_brief_run_replays_what_the_page_says(briefed):
    printed, records, judged = briefed
    documents = [item["doc_id"] for record in records
                 for item in record.get("expected_evidence") or []]
    assert "equipment.md" not in documents                         # Skip
    assert documents.count("leave.md") == 2 and documents.count("travel.md") == 4
    scope = [r for r in records if r.get("provenance", {}).get("out_of_scope")]
    assert [r["provenance"]["out_of_scope"] for r in scope] == ["Salaries and bonuses"]
    verdict = scope[0]["validation"]["judge"]
    assert verdict["decided_by"]["fits_brief"] == "code" and verdict["status"] == "pass"
    assert judged["summary"]["status"] == {"pass": 3, "fix": 4, "unsure": 0}


def test_the_brief_page_quotes_the_real_summary(briefed):
    printed, _, _ = briefed
    real = set(printed.split("\n"))
    blocks = re.findall(r"```text\n(.*?)\n```", PAGE.read_text(encoding="utf-8"), re.S)
    quoted = [line for block in blocks for line in block.split("\n")
              if line.startswith("  brief ")]
    assert quoted and all(line in real for line in quoted), quoted
