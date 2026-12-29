"""The terminal demos of recipe 8: generate a golden set, from the command line and Python.

Both replay a real run (gemma3:4b writes, qwen3:4b checks) from its recorded replies, so
every line is real output and the demos can be redrawn in seconds without Ollama. Ollama is
pointed at a closed port: a reply missing from the recording fails instead of calling a model.
"""

import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
KIT = ROOT / "docs" / "assets" / "cookbook" / "generate"
REPLIES = KIT / "recorded-replies.sqlite"
CLOSED_PORT = "http://127.0.0.1:9"

COMMAND = "rag-titan golden --files docs/ --size 12 --verifier-model qwen3:4b"

# file name -> (title, description, commands shown in the terminal)
DEMOS = {
    "golden-cli": (
        "Generate a golden set with one command",
        "Three policy documents go in; gemma3:4b writes questions, qwen3:4b checks each one,"
        " and golden.json comes out with a question, an answer and an evidence quote.",
        ["# 1. Your documents",
         "ls docs/",
         "# 2. One command: a model writes questions, a second model checks them",
         "export LLM_PROVIDER=ollama LLM_MODEL=gemma3:4b",
         COMMAND,
         "# 3. Your golden set: question, answer, the quote that proves it",
         "head -n 14 golden.json"],
    ),
    "golden-python": (
        "Generate a golden set from Python",
        "A script of a few lines calls generate_golden(): gemma3:4b writes questions,"
        " qwen3:4b checks each one, and the first accepted question is printed.",
        ["# 1. A few lines of Python",
         "cat make_golden.py",
         "# 2. Run it",
         "python make_golden.py"],
    ),
}


def prepare(folder):
    """Copy the documents, the script and the recorded replies into folder.

    Args:
        folder: an empty temporary folder the demo runs in.

    Returns:
        The environment for the demo's commands: Ollama models, Ollama unreachable.
    """
    if not REPLIES.exists():
        raise ValueError(f"{REPLIES} is missing: it holds the recorded replies of the demo")
    folder = Path(folder)
    shutil.copytree(KIT / "documents", folder / "docs")
    shutil.copy(KIT / "make_golden.py", folder)
    (folder / ".rag_titan_eval").mkdir()
    shutil.copy(REPLIES, folder / ".rag_titan_eval" / "cache.sqlite")
    env = dict(os.environ)
    env.pop("LLM_PROVIDER", None)
    env.pop("LLM_MODEL", None)
    env["OLLAMA_HOST"] = CLOSED_PORT
    return env
