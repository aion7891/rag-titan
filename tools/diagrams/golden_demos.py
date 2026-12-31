"""The terminal demos of recipe 8: generate a golden set (command line, Python), judge it, and
do both with a brief.

All replay a real run (gemma3:4b writes, qwen3:4b checks; gemma4:latest and gemma3:4b judge)
from its recorded replies, so every line is real output and the demos can be redrawn in
seconds without Ollama. For generation Ollama is a closed port; for the judge it is
recorded_ollama.py, which knows the recorded model digests and refuses every chat request.
Either way a reply missing from the recording fails instead of calling a model.
"""

import os
import shutil
from pathlib import Path

import recorded_ollama

ROOT = Path(__file__).resolve().parents[2]
KIT = ROOT / "docs" / "assets" / "cookbook" / "generate"
REPLIES = KIT / "recorded-replies.sqlite"
MODELS = KIT / "recorded-models.json"          # the judges' digests, as /api/tags gives them
REPORT = KIT / "recorded-report.json"          # a real `rag-titan evaluate` of recipe 8's set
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
    "golden-judge": (
        "Judge a golden set with two blind models",
        "The 8 questions of recipe 8 are checked again: code first, then gemma4 and gemma3"
        " judge each one blind, and the adjudicator settles what they disagree on.",
        ["# 1. Two blind judges check every record of golden.json (local models)",
         "rag-titan golden judge golden.json --files docs/",
         "# 2. Nothing changed, so a rerun calls no model",
         "rag-titan golden judge golden.json --files docs/",
         "# 3. In CI: is every verdict up to date? No model is needed",
         "rag-titan golden judge golden.json --check"],
    ),
    "golden-one-command": (
        "Write a golden set and judge it, in one command",
        "gemma3:4b writes the questions and qwen3:4b checks them, then gemma4 and gemma3 judge"
        " every record blind, with no second command.",
        ["# One command: write the golden set, then judge it",
         "export LLM_PROVIDER=ollama LLM_MODEL=gemma3:4b",
         COMMAND + " --judge"],
    ),
    "brief-cli": (
        "Generate a golden set with a brief, then judge it",
        "A brief says who asks, what to focus on and what to skip; gemma3:4b writes and"
        " qwen3:4b checks the questions, then gemma4 and gemma3 judge them with the same brief.",
        ["# 1. The brief: who asks, what matters, what to leave out",
         "cat golden-brief.md",
         "# 2. Generate with the brief: gemma3 writes, qwen3 checks",
         "export LLM_PROVIDER=ollama LLM_MODEL=gemma3:4b",
         COMMAND + " --brief golden-brief.md",
         "# 3. Judge the set with the same brief: gemma4 and gemma3, blind",
         "rag-titan golden judge golden.json --files docs/ --brief golden-brief.md"],
    ),
    "brief-python": (
        "Generate a golden set with a brief, then judge it, from Python",
        "A script calls generate_golden() with the brief, prints the first questions, then"
        " calls judge_golden() with the same brief and prints the verdicts.",
        ["# 1. Generate with a brief, then judge: a few lines of Python",
         "cat make_golden_brief.py",
         "# 2. Run it",
         "python make_golden_brief.py"],
    ),
    "golden-score": (
        "Is the golden set good enough? Score it, mark critical questions, split it",
        "Recipe 8's judged golden set is scored by code in five parts, the questions on the"
        " brief's Risks are marked critical, and a test part is kept aside. No model runs.",
        ["# 1. How good is the golden set? Code only, no model",
         "rag-titan golden score golden.json --files docs/ --brief golden-brief.md",
         "# 2. A release must pass the questions on the brief's Risks",
         "rag-titan golden critical golden.json --from-risks --brief golden-brief.md",
         "# 3. Keep a test part aside: tune on one part, score once on the other",
         "rag-titan golden split golden.json"],
    ),
    "golden-keys": (
        "Richer answer keys: suggest, sizes, distractors, new tests from a report",
        "On recipe 8's judged set, gemma4 suggests answer keys and finds look-alike passages,"
        " code sizes the evidence, and a real report's failed questions get new drafts.",
        ["# 1. A model suggests answer keys; you accept them in golden review",
         "rag-titan golden suggest golden.json",
         "# 2. How big is each evidence? Code only, no model",
         "rag-titan golden sizes golden.json --files docs/",
         "# 3. Look-alikes that do not answer: is the gold ranked above them?",
         "rag-titan golden distractors golden.json --files docs/",
         "# 4. New drafts where a real evaluation failed: gemma3 writes, qwen3 checks",
         "export LLM_PROVIDER=ollama LLM_MODEL=gemma3:4b",
         "rag-titan golden from-report golden.json --report report.json --files docs/ "
         "--verifier-model qwen3:4b"],
    ),
}
JUDGE_DEMOS = {"golden-judge", "golden-score", "golden-keys"}  # from recipe 8's golden.json
SCORED = {"golden-score", "golden-keys"}        # ... judged first, from the recording
# they ask the judge, which needs the models' digests: a stand-in Ollama gives the recorded ones
STAND_IN = {"golden-judge", "golden-one-command", "brief-cli", "brief-python", "golden-score",
            "golden-keys"}


def prepare(folder, name=None):
    """Copy the documents, the script and the recorded replies into folder.

    Args:
        folder: an empty temporary folder the demo runs in.
        name: the demo; a judge demo also gets recipe 8's golden.json, and every demo that
            judges a stand-in Ollama.

    Returns:
        The environment for the demo's commands: Ollama models, Ollama unreachable.
    """
    if not REPLIES.exists():
        raise ValueError(f"{REPLIES} is missing: it holds the recorded replies of the demo")
    folder = Path(folder)
    shutil.copytree(KIT / "documents", folder / "docs")
    for name_in_kit in ("make_golden.py", "make_golden_brief.py", "golden-brief.md"):
        shutil.copy(KIT / name_in_kit, folder)
    (folder / ".rag_titan_eval").mkdir()
    shutil.copy(REPLIES, folder / ".rag_titan_eval" / "cache.sqlite")
    env = dict(os.environ)
    env.pop("LLM_PROVIDER", None)
    env.pop("LLM_MODEL", None)
    env["OLLAMA_HOST"] = CLOSED_PORT
    if name in JUDGE_DEMOS:
        _replay_golden(folder)
    if name in STAND_IN:
        env["OLLAMA_HOST"] = recorded_ollama.start(MODELS)
    if name in SCORED:
        _replay_judge(folder, env["OLLAMA_HOST"])
    if name == "golden-keys":
        shutil.copy(REPORT, folder / "report.json")
    return env


def _replay_golden(folder):
    """Write recipe 8's golden.json in folder by replaying its recorded run (no model).

    Args:
        folder: the demo folder, with docs/ and the recorded replies.
    """
    from rag_titan.evaluation import generate_golden
    from rag_titan.llm import OllamaLLM

    here = Path.cwd()
    os.chdir(folder)                     # generate_golden writes next to the working folder
    try:
        generate_golden(files=["docs/"], size=12, show=False,
                        llm=OllamaLLM("gemma3:4b", host=CLOSED_PORT),
                        verifier=OllamaLLM("qwen3:4b", host=CLOSED_PORT))
    finally:
        os.chdir(here)


def _replay_judge(folder, host):
    """Judge recipe 8's golden.json in folder from the recorded replies (no model).

    Args:
        folder: the demo folder, with golden.json, docs/ and the recorded replies.
        host: the stand-in Ollama (recorded_ollama.py), which refuses every chat request.
    """
    from rag_titan.evaluation import judge_golden
    from rag_titan.llm import OllamaLLM

    here = Path.cwd()
    os.chdir(folder)
    try:
        judge_golden("golden.json", files=["docs/"], show=False,
                     judge=OllamaLLM("gemma4:latest", host=host),
                     reviewer=OllamaLLM("gemma3:4b", host=host))
    finally:
        os.chdir(here)
