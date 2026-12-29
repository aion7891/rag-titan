"""The real numbers of recipe 8, for the golden diagrams: generate the set, then judge it.

    numbers = replay()      # {"quality": ..., "judge": ..., "records": [...]}

Both runs replay their recorded replies (golden_demos.py), so no model runs and the numbers are
the same every time. A reply missing from the recording fails instead of calling a model.
"""

import json
import os
import tempfile
from pathlib import Path

from golden_demos import prepare

from rag_titan.evaluation import judge_golden
from rag_titan.llm import OllamaLLM

WRITER, CHECKER = "gemma3:4b", "qwen3:4b"
JUDGE, REVIEWER = "gemma4:latest", "gemma3:4b"


def replay():
    """
    Generate recipe 8's golden set and judge it, from the recording, in a temporary folder.

    Returns:
        {"quality": golden.quality.json, "judge": the judge summary, "records": golden.json
        with the verdicts, "documents": the document names}.
    """
    with tempfile.TemporaryDirectory() as folder:
        env = prepare(folder, "golden-judge")        # writes golden.json from the recording
        here = Path.cwd()
        os.chdir(folder)
        try:
            host = env["OLLAMA_HOST"]
            result = judge_golden("golden.json", files=["docs/"], show=False,
                                  judge=OllamaLLM(JUDGE, host=host),
                                  reviewer=OllamaLLM(REVIEWER, host=host))
            quality = json.loads(Path("golden.quality.json").read_text(encoding="utf-8"))
            documents = sorted(path.name for path in Path("docs").iterdir())
        finally:
            os.chdir(here)
    if result["summary"]["judged"] != result["summary"]["records"]:
        raise ValueError("the judge replay did not judge every record: redo the recording")
    return {"quality": quality, "judge": result["summary"], "records": result["records"],
            "documents": documents}


def example(records, check="completeness"):
    """
    The first record marked "fix" for one check, for the example on the diagram.

    Args:
        records: the judged golden records.
        check: the failed check to look for.

    Returns:
        (question, the required fact the answer leaves out).
    """
    for record in records:
        verdict = record["validation"]["judge"]
        for reason in verdict["reasons"] if verdict["status"] == "fix" else []:
            if reason["check"] == check and "holds: " in reason["reason"]:
                missing = reason["reason"].split("holds: ", 1)[1].split(";", 1)[0]
                return record["question"], missing.strip()
    raise ValueError(f"no record failed {check} with a missing fact: pick another example")
