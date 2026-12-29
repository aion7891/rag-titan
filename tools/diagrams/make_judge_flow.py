"""Draw docs/assets/images/judge-flow.svg: how the golden judge checks one record.

Usage: python tools/diagrams/make_judge_flow.py [--check]   (--check: fail if out of date)

The counts are real: recipe 8's golden set judged by gemma4:latest and gemma3:4b, replayed from
the recorded replies (golden_replay.py). No model runs.
"""

import sys
import textwrap
from pathlib import Path

from golden_flow_parts import arrow, card, chips, frame
from golden_replay import JUDGE, REVIEWER, example, replay

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs" / "assets" / "images" / "judge-flow.svg"
SIZE = (960, 500)


def judge_numbers():
    """Replay the judge run; return the numbers and the example the diagram shows."""
    numbers = replay()
    question, missing = example(numbers["records"])
    return {"decided": numbers["judge"]["decided_by"], "status": numbers["judge"]["status"],
            "records": len(numbers["records"]), "question": question, "missing": missing}


def checks(n):
    """The record, the code checks and the two blind judges; returns [(css, svg)]."""
    return [
        card("record", 0.3, ("neutral", 30, 130, 140, 150), "A record",
             [("small", "question"), ("small", "expected answer"), ("small", "evidence quote"),
              ("small", "required facts")]),
        card("code", 1.3, ("search", 200, 130, 170, 150), "1. Code checks",
             [("small", "no model: numbers in"), ("small", "the evidence, quotes in"),
              ("small", "the documents, Skip"),
              ("small", f"decided {n['decided']['code']} checks")]),
        card("judgea", 2.3, ("llm", 400, 96, 170, 104), "Judge A",
             [("mono", JUDGE), ("small", "labels, quotes its proof")]),
        card("judgeb", 2.3, ("llm", 400, 214, 170, 104), "Judge B",
             [("mono", REVIEWER), ("small", "same message, blind")]),
    ]


def decisions(n):
    """Compare, adjudicator, status and the real example; returns [(css, svg)]."""
    status_css, status_svg = card("status", 5.9, ("neutral", 800, 130, 130, 150), "Status", [])
    for i, (name, count) in enumerate(n["status"].items()):
        status_svg[-1:-1] = chips(816, 168 + i * 36, {name: count})
    found = textwrap.wrap(f'"{n["question"]}"', 96) + textwrap.wrap(
        f'the answer left out: "{n["missing"]}"', 96)
    return [
        card("compare", 3.5, ("search", 600, 130, 150, 150), "2. Code compares",
             [("small", "each open check:"), ("small", "both agree: their"),
              ("small", "labels decide"), ("small", f"{n['decided']['judges']} checks")]),
        card("adjudicate", 4.7, ("llm", 600, 320, 150, 130), "3. Adjudicator",
             [("small", "only what A and B"), ("small", "disagree on, with"),
              ("small", "proof; none: unsure"),
              ("small", f"{n['decided']['adjudicator']} checks")]),
        (status_css, status_svg),
        card("example", 7.1, ("neutral", 30, 340, 540, 110), "A real fix from this run",
             [("small", line) for line in found] + [("small", "check failed: completeness")]),
    ]


def render():
    """Return the full SVG text."""
    n = judge_numbers()
    parts = checks(n) + decisions(n)
    body = ['<text class="title" x="30" y="44">How the golden judge checks a record</text>',
            '<text class="sub" x="30" y="68">rag-titan golden judge golden.json --files docs/'
            '</text>']
    body += arrow([(172, 205), (196, 205)])
    body += arrow([(372, 180), (396, 150)]) + arrow([(372, 230), (396, 262)])
    body += arrow([(572, 148), (596, 178)]) + arrow([(572, 264), (596, 234)])
    body += arrow([(752, 205), (796, 205)], "agree", (758, 196))
    body += arrow([(675, 282), (675, 316)], "disagree", (682, 304))
    body += arrow([(752, 385), (865, 385), (865, 284)])
    for _, svg in parts:
        body += svg
    body.append(f'<text class="small" x="30" y="482">Real counts: the {n["records"]} records of '
                'recipe 8, replayed from the recorded run. A judge only labels; code scores.'
                '</text>')
    decided = ", ".join(f"{k} {v}" for k, v in n["decided"].items() if v)
    desc = (f"Code checks a record first, with no model. Then {JUDGE} and {REVIEWER} label it "
            "blind, from the same message. Code compares them; an adjudicator settles what "
            f"they disagree on. Checks decided by: {decided}. Status: "
            + ", ".join(f"{k} {v}" for k, v in n["status"].items()) + ".")
    return frame(SIZE, "How the golden judge checks a record", desc,
                 "".join(css for css, _ in parts), body)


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
