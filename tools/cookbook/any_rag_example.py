"""
Build the "evaluate your own RAG" kit and run its commands for real.

docs/assets/cookbook/any-rag/ holds two hand-written scripts (my_rag.py, evaluate_my_rag.py).
This module adds the documents and golden questions (made from the weakness-map kit's
offices, so both kits tell the same story), runs every command of the recipe in a temporary
folder, and saves what they printed in any-rag/expected/run.txt. The docs quote that file.

Used by build_examples.py; nothing here is part of the package.
"""

import importlib.util
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

from your_rag_example import transcript

COOKBOOK = Path(__file__).resolve().parents[2] / "docs/assets/cookbook"
SOURCE = COOKBOOK / "any-rag"
SCRIPTS = ("my_rag.py", "evaluate_my_rag.py")
EVALUATE = "python evaluate_my_rag.py --top-k {} --output {}"

COMMANDS = [
    "# 1. Evaluate your RAG with one call",
    EVALUATE.format(3, "top3.json"),
    "# 2. A second setup: only the best passage",
    EVALUATE.format(1, "top1.json"),
    "# 3. Which is better, or is it noise?",
    "rag-titan compare top1.json top3.json --names top-1 top-3",
    "# 4. Only logs? Score them the same way",
    "python my_rag.py --log logs.jsonl",
    "rag-titan evaluate --runs logs.jsonl --golden golden.json --files documents"
    " --rename query=question response=answer docs=retrieved --output logs-report.json --k 3",
]


def corpus_files():
    """The documents and golden questions, made with the weakness-map kit's functions."""
    spec = importlib.util.spec_from_file_location(
        "weakness_make_data", COOKBOOK / "weakness-map" / "make_data.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    documents, facts = module.write_documents()
    golden, seen = [], set()
    for record in module.write_golden(facts):
        two_ways = not record["id"].startswith("f") or record["id"].endswith(("-0", "-1"))
        if two_ways and record["question"] not in seen:      # each question text once
            seen.add(record["question"])
            golden.append(record)
    files = {f"documents/{name}": (text + "\n").encode() for name, text in documents.items()}
    files["golden.json"] = (json.dumps(golden, indent=1) + "\n").encode()
    return files


def any_rag_files():
    """Return {"any-rag/<name>": bytes}: scripts, documents, golden.json and expected/run.txt."""
    sources = {name: (SOURCE / name).read_bytes() for name in SCRIPTS}
    sources.update(corpus_files())
    home = os.getcwd()
    with tempfile.TemporaryDirectory() as folder:
        for name, content in sources.items():
            Path(folder, name).parent.mkdir(parents=True, exist_ok=True)
            Path(folder, name).write_bytes(content)
        os.chdir(folder)
        sys.path.insert(0, folder)              # evaluate_my_rag.py imports my_rag
        try:
            text = transcript(COMMANDS)
        finally:
            sys.path.remove(folder)
            sys.modules.pop("my_rag", None)
            os.chdir(home)
            shutil.rmtree(Path(folder, "__pycache__"), ignore_errors=True)
    files = {f"any-rag/{name}": content for name, content in sources.items()}
    files["any-rag/expected/run.txt"] = text.lstrip("\n").encode()
    return files
