"""Draw docs/assets/images/score-flow.svg: `rag-titan golden score`, critical questions, split.

Usage: python tools/diagrams/make_score_flow.py [--check]   (--check: fail if out of date)

The numbers are real: recipe 8's golden set is replayed from its recorded run and judged
(golden_replay.py), then scored by code with the kit's documents and brief, as
`rag-titan golden score golden.json --files docs/ --brief golden-brief.md` does. No model runs.
"""

import sys
from pathlib import Path
from xml.sax.saxutils import escape

from golden_flow_parts import arrow, card, frame
from golden_replay import replay

from rag_titan.evaluation.brief import load_brief
from rag_titan.evaluation.generate.fingerprints import read_documents
from rag_titan.evaluation.golden_score import golden_score
from rag_titan.evaluation.golden_score.risks import covering_ids, risk_items
from rag_titan.evaluation.golden_split import split_golden

ROOT = Path(__file__).resolve().parents[2]
KIT = ROOT / "docs" / "assets" / "cookbook" / "generate"
OUT = ROOT / "docs" / "assets" / "images" / "score-flow.svg"
SIZE = (960, 540)
COMMAND = "rag-titan golden score golden.json --files docs/ --brief golden-brief.md"
CSS = '.count-s { font: 700 22px system-ui, -apple-system, "Segoe UI", sans-serif; fill: #0f172a; }'
SHOWN_STAGES = ("chunking", "answer", "unanswerable", "multi_hop")


def score_numbers():
    """Replay and judge recipe 8, score it; return the numbers the diagram shows."""
    records = replay()["records"]
    brief = load_brief(str(KIT / "golden-brief.md"))
    report = golden_score(records, documents=read_documents([str(KIT / "documents")]),
                          brief=brief)
    risks = {item: covering_ids(records, item) for item in risk_items(brief)}
    split = split_golden([{**record, "critical": any(record["id"] in ids
                                                     for ids in risks.values())}
                          for record in records])
    return {"questions": report["questions"], "score": report["score"],
            "parts": {letter: (part["name"], part["score"], part["detail"])
                      for letter, part in report["parts"].items()},
            "passed": sum(record["validation"]["judge"]["status"] == "pass"
                          for record in records),
            "readiness": {row["stage"]: (row["status"], row["count"])
                          for row in report["readiness"]},
            "risks": risks, "tune": len(split["tune"]), "test": len(split["test"]),
            "groups": split["groups"]}


def columns(x, y, rows, offsets, css="mono-s"):
    """
    Rows of text in columns (SVG joins repeated spaces, so each column is its own text).

    Args:
        x: left edge of the first column.
        y: baseline of the first row; rows are 18 px apart.
        rows: [(text of each column)].
        offsets: where each column starts, from x.
        css: the class of every text.
    """
    return [f'<text class="{css}" x="{x + offset}" y="{y + i * 18}">{escape(str(text))}</text>'
            for i, row in enumerate(rows) for offset, text in zip(offsets, row)]


def part_rows(n):
    """One row per part: letter and name, score from 0 to 100, detail (shortened)."""
    return [(f"{letter} {name}", "n/a" if score is None else round(100 * score),
             detail.split(" (")[0]) for letter, (name, score, detail) in n["parts"].items()]


def cards(n):
    """Every card of the diagram; returns [(css, svg)]."""
    risk, ids = next(iter(n["risks"].items()))
    parts = card("parts", 1.5, ("search", 234, 96, 478, 200), "1. Five parts, by code (no model)",
                 [("small", "")] * 5 + [("small", "an n/a part is left out and named")])
    parts[1][-1:-1] = columns(248, 146, part_rows(n), (0, 120, 150))
    ready = card("ready", 3.9, ("neutral", 30, 330, 290, 150), "3. Ready for each stage?", [])
    ready[1][-1:-1] = columns(44, 380, [(stage, *n["readiness"][stage])
                                        for stage in SHOWN_STAGES], (0, 120, 190))
    return [
        card("golden", 0.3, ("neutral", 30, 96, 180, 200), "golden.json",
             [("small", f"{n['questions']} questions,"),
              ("small", f"{n['passed']} passed the judge"),
              ("small", "+ your documents"), ("small", "+ your brief's Risks")]),
        parts,
        card("score", 2.7, ("llm", 736, 96, 194, 200), "2. One score",
             [("count-s", f"{n['score']}/100"), ("small", "the weighted mean"),
              ("small", "of the parts;"), ("small", "--weights V=2 counts"),
              ("small", "V twice; every part"), ("small", "and weight is printed")]),
        ready,
        card("critical", 5.1, ("search", 344, 330, 300, 150), "4. Critical questions",
             [("mono-s", "golden critical --from-risks"),
              ("small", f"\"{risk}\": {', '.join(ids) or 'none'}"),
              ("mono-s", "evaluate --fail-on-critical"),
              ("small", "exits 1 when one does not pass")]),
        card("split", 6.3, ("neutral", 668, 330, 262, 150), "5. A test part aside",
             [("mono-s", "golden split golden.json"),
              ("small", f"{n['tune']} to tune, {n['test']} to test"),
              ("small", f"{n['groups']} groups kept on one side;"),
              ("small", "critical questions in both")]),
    ]


def render():
    """Return the full SVG text."""
    n = score_numbers()
    parts = cards(n)
    body = ['<text class="title" x="30" y="44">Is the golden set good enough to trust a '
            'score?</text>', f'<text class="mono" x="30" y="70">{COMMAND}</text>']
    for points in ([(212, 196), (230, 196)], [(714, 196), (732, 196)],
                   [(120, 298), (120, 326)], [(473, 298), (473, 312), (494, 312), (494, 326)],
                   [(833, 298), (833, 312), (799, 312), (799, 326)]):
        body += arrow(points)
    for _, svg in parts:
        body += svg
    body.append('<text class="small" x="30" y="510">Real numbers: recipe 8 of the cookbook, '
                f'{n["questions"]} questions written from 12 asked, judged, scored with the '
                'brief of the kit.</text>')
    desc = (f"{COMMAND}: {n['questions']} questions, scored by code in five parts ("
            + ", ".join(f"{letter} {name} {'n/a' if score is None else round(100 * score)}"
                        for letter, (name, score, _) in n["parts"].items())
            + f"), one score {n['score']}/100, readiness for each stage, critical questions "
            f"from the brief's Risks and a split into {n['tune']} to tune and {n['test']} to "
            "test.")
    return frame(SIZE, "rag-titan golden score: is the golden set good enough?", desc,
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
