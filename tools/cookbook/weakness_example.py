"""
Run the "weakness map" recipe for real and return its files.

The hand-written script lives in docs/assets/cookbook/weakness-map/. This module runs every
command of the recipe on it, in a temporary folder, and saves what the commands printed under
weakness-map/expected/. The docs page quotes that file, so every line it shows is real output.

Used by build_examples.py; nothing here is part of the package.
"""

import os
import re
import shutil
import tempfile
from pathlib import Path

from your_rag_example import transcript

SOURCE = Path(__file__).resolve().parents[2] / "docs/assets/cookbook/weakness-map"
EVALUATE = "rag-titan evaluate --input {} --golden golden.json --output {} --k 5"

# the recipe, command by command; a "# text" line is only a caption
COMMANDS = [
    "# 1. A stand-in RAG answers 222 golden questions and logs what it did",
    "python make_data.py",
    "# 2. Score it and read the weakness map",
    EVALUATE.format("data.json", "report.json"),
    "# 3. The Paris policy was never indexed: index it, run again, compare with run 1",
    EVALUATE.format("data-fixed.json", "fixed.json") + " --baseline report.json",
    "# 4. A small test set: is a drop real, or noise?",
    "rag-titan evaluate --input data-small.json --output small.json --k 5",
    "rag-titan evaluate --input data-small-wobble.json --output wobble.json"
    " --baseline small.json --k 5 --fail-on-regression",
]
# the Markdown report has a date in its second line: written as a fixed text
GENERATED = re.compile(r"^Generated: .*$", re.M)


def source_files():
    """Return {relative name: bytes} of the hand-written kit files."""
    return {path.relative_to(SOURCE).as_posix(): path.read_bytes()
            for path in sorted(SOURCE.rglob("*"))
            if path.is_file() and path.relative_to(SOURCE).parts[0]
            not in ("expected", "__pycache__") and path.suffix in (".py", ".txt")}


def weakness_files():
    """Return {"weakness-map/<name>": bytes}: the kit's sources and its expected/ outputs."""
    sources = source_files()
    home = os.getcwd()
    with tempfile.TemporaryDirectory() as folder:
        for name, content in sources.items():
            Path(folder, name).write_bytes(content)
        os.chdir(folder)
        try:
            text = transcript(COMMANDS)
            markdown = Path("report.md").read_text(encoding="utf-8")
        finally:
            os.chdir(home)
            shutil.rmtree(Path(folder, "__pycache__"), ignore_errors=True)
    expected = {"run.txt": text.lstrip("\n").encode(),
                "report.md": GENERATED.sub("Generated: (the date of your run)", markdown).encode()}
    files = {f"weakness-map/{name}": content for name, content in sources.items()}
    files.update({f"weakness-map/expected/{name}": data for name, data in expected.items()})
    return files
