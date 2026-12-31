"""Record the model replies of recipe 8's demos again, then keep only the replies they use.

Usage: python tools/diagrams/record_golden_replies.py [--prune-only]

Run it when a prompt of the generator or the judge changes (the replay tests then fail with
"not recorded"). Recipe 8 without a brief also gets the answer-key commands of 0.16.8:
`golden suggest`, `golden distractors` (gemma4) and `golden from-report` on the recorded
report of a real evaluation (gemma3:4b writes, qwen3:4b checks). It needs Ollama with
gemma3:4b, qwen3:4b and gemma4:latest, the models whose digests are in recorded-models.json.
1. record: each demo flow runs against Ollama; every reply goes into recorded-replies.sqlite
   (a reply already there costs nothing, so only what changed is asked);
2. prune: the same flows replay with no model while every reply used is noted; the rest
   (replies of old prompts) is deleted. Then redraw the demos and the diagrams.
"""

import os
import shutil
import sqlite3
import sys
import tempfile
from pathlib import Path

import recorded_ollama
from golden_demos import CLOSED_PORT, KIT, MODELS, REPLIES, REPORT

import rag_titan.evaluation.runtime.cached_llm as cached_llm
from rag_titan.evaluation import generate_golden, judge_golden
from rag_titan.evaluation.generate.distractors import find_distractors
from rag_titan.evaluation.generate.fingerprints import read_documents
from rag_titan.evaluation.generate.from_report import golden_from_report
from rag_titan.evaluation.generate.suggest import suggest_keys
from rag_titan.llm import OllamaLLM

FLOWS = {"plain": None, "brief": "golden-brief.md"}       # recipe 8, then with the brief


def run_flows(workspace, writer_host, judge_host):
    """
    Generate and judge recipe 8's set, without and with the brief, each in its own folder.

    Args:
        workspace: the folder of cache.sqlite, shared by every flow.
        writer_host: the Ollama address of the writer and the checker.
        judge_host: the Ollama address of the judges.
    """
    for name, brief in FLOWS.items():
        with tempfile.TemporaryDirectory() as folder:
            shutil.copytree(KIT / "documents", Path(folder) / "docs")
            shutil.copy(KIT / "golden-brief.md", folder)
            here = Path.cwd()
            os.chdir(folder)
            try:
                generate_golden(files=["docs/"], size=12, brief=brief, show=False,
                                workspace=str(workspace),
                                llm=OllamaLLM("gemma3:4b", host=writer_host),
                                verifier=OllamaLLM("qwen3:4b", host=writer_host))
                result = judge_golden("golden.json", files=["docs/"], brief=brief,
                                      workspace=str(workspace), show=False,
                                      judge=OllamaLLM("gemma4:latest", host=judge_host),
                                      reviewer=OllamaLLM("gemma3:4b", host=judge_host))
                if brief is None:
                    run_keys_flow(workspace, writer_host, judge_host)
            finally:
                os.chdir(here)
        print(f"{name}: {result['summary']['status']}", flush=True)
        if result["summary"]["stopped"]:
            sys.exit(f"{name} stopped: {result['summary']['stopped']}")


def run_keys_flow(workspace, writer_host, judge_host):
    """
    The answer-key commands of the golden-keys demo, on the judged golden.json of the folder.

    Args:
        workspace: the folder of cache.sqlite.
        writer_host: the Ollama address of the writer and the checker.
        judge_host: the Ollama address of the judge (gemma4 suggests and finds distractors).
    """
    judge = OllamaLLM("gemma4:latest", host=judge_host)
    suggest_keys("golden.json", judge, workspace=str(workspace))
    find_distractors("golden.json", read_documents(["docs/"]), judge, workspace=str(workspace))
    golden_from_report(str(REPORT), "golden.json", files=["docs/"], workspace=str(workspace),
                       llm=OllamaLLM("gemma3:4b", host=writer_host),
                       verifier=OllamaLLM("qwen3:4b", host=writer_host))


def used_keys(workspace):
    """Replay every flow with no model; return the cache keys it looked up."""
    seen, original = set(), cached_llm.cache_key

    def noting(model, messages):
        key = original(model, messages)
        seen.add(key)
        return key

    cached_llm.cache_key = noting
    try:
        run_flows(workspace, CLOSED_PORT, recorded_ollama.start(MODELS))
    finally:
        cached_llm.cache_key = original
    return seen


def prune(path, keep):
    """Delete the replies not in keep; return (kept, deleted)."""
    with sqlite3.connect(path) as db:
        rows = [key for (key,) in db.execute("SELECT key FROM replies")]
        gone = [key for key in rows if key not in keep]
        db.executemany("DELETE FROM replies WHERE key = ?", [(key,) for key in gone])
    with sqlite3.connect(path) as db:
        db.execute("VACUUM")
    return len(rows) - len(gone), len(gone)


def main():
    """Record (unless --prune-only), prune, and copy the result over recorded-replies.sqlite."""
    with tempfile.TemporaryDirectory() as workspace:
        cache = Path(workspace) / "cache.sqlite"
        shutil.copy(REPLIES, cache)
        if "--prune-only" not in sys.argv:
            run_flows(workspace, os.environ.get("OLLAMA_HOST"), os.environ.get("OLLAMA_HOST"))
        kept, deleted = prune(cache, used_keys(workspace))
        shutil.copy(cache, REPLIES)
    print(f"{REPLIES.name}: {kept} replies kept, {deleted} unused deleted")


if __name__ == "__main__":
    main()
