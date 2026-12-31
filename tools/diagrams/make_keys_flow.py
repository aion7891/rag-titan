"""Draw docs/assets/images/keys-flow.svg: the richer answer keys of rag-titan 0.16.8.

Usage: python tools/diagrams/make_keys_flow.py [--check]   (--check: fail if out of date)

The numbers are real: recipe 8's golden set is replayed and judged from its recorded run
(golden_demos.py), then `golden suggest`, `golden sizes`, `golden distractors` and `golden
from-report` (on the recorded report of a real evaluation) replay their recorded replies, as
the golden-keys terminal demo does. No model runs.
"""

import json
import os
import sys
import tempfile
from pathlib import Path

from golden_demos import CLOSED_PORT, prepare
from golden_flow_parts import arrow, card, frame

from rag_titan.evaluation.generate.distractors import find_distractors
from rag_titan.evaluation.generate.fingerprints import read_documents
from rag_titan.evaluation.generate.from_report import golden_from_report
from rag_titan.evaluation.generate.suggest import suggest_keys
from rag_titan.evaluation.golden import load_golden
from rag_titan.evaluation.golden_sizes import label_sizes
from rag_titan.llm import OllamaLLM

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs" / "assets" / "images" / "keys-flow.svg"
SIZE = (960, 540)
CSS = '.count-s { font: 700 22px system-ui, -apple-system, "Segoe UI", sans-serif; fill: #0f172a; }'


def keys_numbers():
    """Replay recipe 8 and the four answer-key commands; return what the diagram shows."""
    with tempfile.TemporaryDirectory() as folder:
        host = prepare(folder, "golden-keys")["OLLAMA_HOST"]
        here = Path.cwd()
        os.chdir(folder)
        try:
            documents = read_documents(["docs/"])
            judge = OllamaLLM("gemma4:latest", host=host)
            suggested = suggest_keys("golden.json", judge)
            sizes = label_sizes("golden.json", documents)
            distractors = find_distractors("golden.json", documents, judge)
            drafts = golden_from_report("report.json", "golden.json", files=["docs/"],
                                        llm=OllamaLLM("gemma3:4b", host=CLOSED_PORT),
                                        verifier=OllamaLLM("qwen3:4b", host=CLOSED_PORT))
            records = load_golden("golden.json")
            report = json.loads(Path("report.json").read_text(encoding="utf-8"))
        finally:
            os.chdir(here)
    return {"questions": len(records), "suggested": suggested, "sizes": sizes,
            "distractors": distractors, "drafts": drafts,
            "keys": _first_keys(records), "look_alike": _first_distractor(records, documents),
            "above": report["retrieval"]["summary"]["gold_above_distractors"],
            "failed": [(item["id"], item["code"]) for item in report["analysis"]["failures"]]}


def _first_keys(records):
    """(fact, its first suggested variant, the first suggested claim) of the first record."""
    for record in records:
        keys = record.get("suggested") or {}
        if keys.get("fact_variants") and keys.get("forbidden_claims"):
            fact, variants = next(iter(keys["fact_variants"].items()))
            return fact, variants[0], keys["forbidden_claims"][0]
    raise ValueError("no record got both kinds of suggestion: pick another example")


def _first_distractor(records, documents):
    """(question, the first sentence of its first distractor) of the first record with one."""
    for record in records:
        for span in record.get("related_evidence") or []:
            text = documents[span["doc_id"]][span["start"]:span["end"]]
            return record["question"], text.split(". ")[0].strip() + "."
    raise ValueError("no record got a distractor: pick another example")


def cards(n):
    """Every card of the diagram; returns [(css, svg)]."""
    fact, variant, claim = n["keys"]
    question, look_alike = n["look_alike"]
    sizes, found, drafts = n["sizes"], n["distractors"], n["drafts"]
    near = next(d["question"] for d in drafts["drafts"] if d.get("answerable") is False)
    return [
        card("golden", 0.3, ("neutral", 30, 96, 180, 200), "golden.json",
             [("small", f"{n['questions']} questions,"), ("small", "judged (recipe 8)"),
              ("small", "+ your documents"), ("small", "+ a real report")]),
        card("suggest", 1.5, ("search", 234, 96, 300, 200), "1. golden suggest",
             [("small", "gemma4 suggests, code checks:"), ("mono-s", f"'{fact}' = '{variant}'"),
              ("mono-s", f"never '{claim}'"),
              ("small", f"{n['suggested']['suggested']} of {n['suggested']['asked']} questions "
                        "got suggestions;"), ("small", "no score reads them yet")]),
        card("review", 2.7, ("neutral", 558, 96, 180, 200), "2. golden review",
             [("small", "a person accepts"), ("small", "all, some or none;"),
              ("small", "kept with by and at"), ("small", "(--by or"),
              ("small", "RAG_TITAN_REVIEWER)")]),
        card("scored", 3.9, ("llm", 762, 96, 168, 200), "3. Scored by code",
             [("small", f"'{variant}' counts"), ("small", f"as '{fact}';"),
              ("small", f"'{claim}' fails"), ("small", "the answer:"),
              ("mono-s", "FORBIDDEN_CLAIM")]),
        card("sizes", 5.1, ("neutral", 30, 330, 210, 150), "4. golden sizes (code)",
             [("small", f"{sizes['short']} short, {sizes['long']} long,"),
              ("small", f"{sizes['crossing']} crossing a heading;"),
              ("mono-s", "evaluate --blocks"), ("small", "are tables kept whole?")]),
        card("distract", 6.3, ("search", 264, 330, 330, 150), "5. golden distractors",
             [("small", f"{found['found']} of {found['asked']} questions got look-alikes:"),
              ("small", _short(question, 46)), ("small", "≠ " + _short(look_alike, 44)),
              ("small", f"gold above distractors: {n['above']:.2f}")]),
        card("report", 7.5, ("neutral", 618, 330, 312, 150), "6. golden from-report",
             [("small", f"{len(n['failed'])} failed in a real report ->"),
              ("small", f"{drafts['rewrites']} rewrites, {drafts['near_misses']} near miss:"),
              ("small", "…" + near[-44:].split(" ", 1)[1]), ("small", "drafts for golden review")]),
    ]


def _short(text, size):
    """The text, cut to size characters with an ellipsis."""
    return text if len(text) <= size else text[:size - 1].rstrip() + "…"


def render():
    """Return the full SVG text."""
    n = keys_numbers()
    parts = cards(n)
    body = ['<text class="title" x="30" y="44">Richer answer keys: exact, approved, and '
            'tests where it broke</text>',
            '<text class="mono" x="30" y="70">rag-titan golden suggest · review · sizes · '
            'distractors · from-report</text>']
    for points in ([(212, 196), (230, 196)], [(536, 196), (554, 196)], [(740, 196), (758, 196)],
                   [(120, 298), (120, 326)], [(240, 405), (260, 405)],
                   [(596, 405), (614, 405)]):
        body += arrow(points)
    for _, svg in parts:
        body += svg
    body.append('<text class="small" x="30" y="510">Real numbers: recipe 8 of the cookbook, '
                'replayed with its recorded replies (gemma4 suggests and finds look-alikes; '
                'gemma3:4b writes, qwen3:4b checks).</text>')
    desc = (f"{n['questions']} judged questions: gemma4 suggested answer keys for "
            f"{n['suggested']['suggested']}, a person accepts them in golden review, and code "
            f"scores them; evidence sizes {n['sizes']['short']} short; distractors for "
            f"{n['distractors']['found']} questions, gold above distractors {n['above']:.2f}; "
            f"{len(n['failed'])} failed questions of a real report gave "
            f"{n['drafts']['near_misses']} near miss to review.")
    return frame(SIZE, "rag-titan 0.16.8: richer answer keys", desc,
                 CSS + "".join(css for css, _ in parts), body)


def main():
    """Draw the image, or with --check fail if it is out of date."""
    svg = render()
    if "--check" in sys.argv:
        if not OUT.exists() or OUT.read_text(encoding="utf-8") != svg:
            sys.exit(f"Out of date: {OUT.name}. Run this script to redraw it.")
        return
    OUT.write_text(svg, encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
