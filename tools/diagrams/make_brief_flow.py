"""Draw docs/assets/images/brief-flow.svg: what a brief does while a golden set is generated.

Usage: python tools/diagrams/make_brief_flow.py [--check]   (--check: fail if out of date)

It runs the REAL brief code on recipe 8's three policies: which passages Focus and Skip pick
(brief_match.py), the text the writer's prompt gets (brief.py) and the Out of scope topics.
The questions the models then write are not drawn: they differ from run to run.
"""

import sys
from pathlib import Path
from xml.sax.saxutils import escape

from brief_flow_parts import (
    STYLE,
    draw_brief,
    draw_end,
    passage_lane,
    scope_lane,
    writer_lane,
)

from rag_titan.evaluation.adapters.documents import DocumentSource
from rag_titan.evaluation.brief import guidance, load_brief
from rag_titan.evaluation.brief_match import settle_brief
from rag_titan.evaluation.generate.passages import split_passages

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs" / "assets" / "cookbook" / "generate" / "documents"
OUT = ROOT / "docs" / "assets" / "images" / "brief-flow.svg"

BRIEF = """## Who asks
New employees in their first month.

## Focus
Leave and holidays

## Skip
equipment.md

## Risks
Wrong deadlines and amounts of money.

## Out of scope
Salaries and bonuses
Working from home"""
COMMAND = "rag-titan golden --files docs/ --size 20 --brief golden-brief.md"


def brief_results():
    """Run the real brief code; return ([(doc, tag)], writer lines, out-of-scope topics)."""
    texts = DocumentSource([str(DOCS)], None).documents_for(set())
    passages = [p for doc_id, text in texts.items() for p in split_passages(doc_id, text)]
    brief, skip, focus = settle_brief(load_brief(BRIEF), passages, texts)
    tags = {}
    for passage in passages:
        tag = "skip" if passage["id"] in skip else "focus" if passage["id"] in focus else "rest"
        tags.setdefault(passage["doc_id"], tag)
    writer = [line for line in guidance(brief, "write").splitlines() if line.startswith("- ")]
    return sorted(tags.items()), writer, brief["changed"]["out_of_scope"]


def render():
    """Return the full SVG text."""
    tags, writer, topics = brief_results()
    parts = [passage_lane(tags), writer_lane(writer), scope_lane(topics), draw_end()]
    css = STYLE + "".join(part[0] for part in parts)
    body = "\n  ".join(draw_brief(BRIEF) + [line for part in parts for line in part[1]])
    picked = ", ".join(f"{doc} {tag}" for doc, tag in tags)
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 590"
     width="960" height="590" role="img" aria-labelledby="title desc">
  <title id="title">What a brief does while a golden set is generated</title>
  <desc id="desc">{escape(f"A brief on recipe 8's three policies. Code picks the passages: "
                          f"{picked}. The writer's prompt gets: {' '.join(writer)} Up to half "
                          f"of the unanswerable questions ask about: {', '.join(topics)}. The "
                          "usual checks then run, and golden.json comes out.")}</desc>
  <defs>
    <style>{css}</style>
    <marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7"
            orient="auto-start-reverse"><path d="M0 0 L10 5 L0 10 z" fill="#64748b"/></marker>
  </defs>
  <rect class="bg" x="0.5" y="0.5" width="959" height="589" rx="16"/>
  <text class="title" x="30" y="44">A brief steers the golden set: what to ask, from where</text>
  <text class="sub" x="30" y="68">{COMMAND}</text>
  {body}
  <text class="small" x="30" y="568">Real output of rag-titan's brief code on recipe 8's three \
policies. The questions the models write differ from run to run.</text>
</svg>
"""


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
