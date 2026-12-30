"""Tests that the golden judge demo of recipe 8 still replays its recorded run, with no model.

The demo and the docs show a real run (gemma4:latest and gemma3:4b judge recipe 8's golden
set). Its replies are in recorded-replies.sqlite and the models' digests in
recorded-models.json. If the judge asks different prompts, the replies no longer match and
these tests fail: run tools/diagrams/record_golden_replies.py (Ollama), then redraw the
demos (tools/diagrams/make_terminal_demos.py) and update the docs.
"""

import json
import re
import shutil
from pathlib import Path

import pytest
from fake_ollama import fake_ollama  # noqa: F401  (the fixture)

import rag_titan.config as config
from rag_titan import cli
from rag_titan.evaluation import generate_golden
from rag_titan.llm import OllamaLLM

ROOT = Path(__file__).parent.parent
KIT = ROOT / "docs" / "assets" / "cookbook" / "generate"
PAGE = ROOT / "docs" / "golden-judge.md"
CLOSED_PORT = "http://127.0.0.1:9"

# the source package on PyPI has the tests but not docs/
pytestmark = pytest.mark.skipif(not KIT.is_dir(), reason="the cookbook is only in the repository")


@pytest.fixture
def judged(tmp_path, monkeypatch, fake_ollama, capsys):  # noqa: F811
    """Recipe 8's golden set, judged from the recording; returns (folder, printed, server)."""
    shutil.copytree(KIT / "documents", tmp_path / "docs")
    (tmp_path / ".rag_titan_eval").mkdir()
    shutil.copy(KIT / "recorded-replies.sqlite", tmp_path / ".rag_titan_eval" / "cache.sqlite")
    monkeypatch.chdir(tmp_path)
    generate_golden(files=["docs/"], size=12, llm=OllamaLLM("gemma3:4b", host=CLOSED_PORT),
                    verifier=OllamaLLM("qwen3:4b", host=CLOSED_PORT), show=False)
    fake_ollama.replies["/api/tags"] = (200, (KIT / "recorded-models.json").read_text())
    fake_ollama.reply = (503, '{"error": "not recorded"}')     # any chat call fails
    monkeypatch.setattr(config, "load_dotenv", None)
    for name in ("LLM_PROVIDER", "LLM_MODEL", "OLLAMA_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("OLLAMA_HOST", fake_ollama.address)
    capsys.readouterr()
    cli.main(["golden", "judge", "golden.json", "--files", "docs/"])
    return tmp_path, capsys.readouterr().out, fake_ollama


def test_the_recorded_judge_run_replays_without_a_model(judged):
    folder, printed, server = judged
    assert "pass 6 · fix 2 · unsure 0" in printed
    assert [r for r in server.requests if r.get("method") != "GET"] == []      # no chat call
    records = json.loads((folder / "golden.json").read_text(encoding="utf-8"))
    verdicts = {r["id"]: r["validation"]["judge"] for r in records}
    assert verdicts["g-0004"]["status"] == "fix"                 # the finance office is missing
    assert "finance office" in json.dumps(verdicts["g-0004"]["reasons"])
    assert verdicts["g-0003"]["status"] == "pass"     # "leave request?": clear (clarity-2)


def test_the_judge_page_quotes_only_lines_of_the_replayed_run(judged):
    _, printed, _ = judged
    real = set(printed.split("\n"))
    blocks = re.findall(r"```text\n(.*?)\n```", PAGE.read_text(encoding="utf-8"), re.S)
    judge_blocks = [block for block in blocks if block.startswith("Golden judge:")]
    assert judge_blocks
    for block in judge_blocks:
        for line in block.split("\n"):
            assert line == "..." or line in real, f"not in the replayed run: {line!r}"
