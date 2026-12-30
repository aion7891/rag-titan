"""Draw docs/assets/images/auto-flow.svg: `rag-titan evaluate --auto --judge`, one command.

Usage: python tools/diagrams/make_auto_flow.py [--check]   (--check: fail if out of date)

The numbers are real: recipe 8's run is replayed from its recorded replies (golden_replay.py),
and the trust line is the one evaluate --auto prints for it (trust.trust_notice). No model
runs. The RAG's own score is not drawn: it depends on the RAG you test.
"""

import sys
import textwrap
from pathlib import Path

from golden_flow_parts import arrow, card, chips, frame
from golden_replay import CHECKER, JUDGE, REVIEWER, WRITER, replay

from rag_titan.evaluation.trust import is_trusted, trust_notice

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs" / "assets" / "images" / "auto-flow.svg"
SIZE = (960, 540)
COMMAND = "rag-titan evaluate --files docs/ --auto --judge"
CSS = '.count-s { font: 700 18px system-ui, -apple-system, "Segoe UI", sans-serif; fill: #0f172a; }'


def auto_numbers():
    """Replay recipe 8; return the numbers the diagram shows."""
    numbers = replay()
    records = numbers["records"]
    used = [record for record in records if is_trusted(record, "judged")]
    notice = trust_notice(records, used, "judged", "golden.json").split("\n")[0]
    return {"documents": numbers["documents"], "kept": len(records), "used": len(used),
            "status": numbers["judge"]["status"], "notice": notice}


def top_row(n):
    """Documents, the golden set, the fingerprints, the judges; returns [(css, svg)]."""
    judge_css, judge_svg = card(
        "judge", 3.9, ("llm", 664, 96, 266, 170), "3. Two models judge it",
        [("mono", JUDGE), ("mono", f"+ {REVIEWER}, blind"), ("small", "only new or changed"),
         ("small", "records cost calls")])
    judge_svg[-1:-1] = chips(678, 222, n["status"])
    return [
        card("docs", 0.3, ("neutral", 30, 96, 170, 170), "Your documents",
             [("mono", name) for name in n["documents"]]),
        card("golden", 1.5, ("search", 224, 96, 200, 170), "1. golden.json",
             [("small", "there: used again,"), ("small", "no model writes it"),
              ("small", "missing: a model writes it"), ("mono", f"{WRITER} + {CHECKER}"),
              ("count-s", f"{n['kept']} records")]),
        card("fresh", 2.7, ("neutral", 448, 96, 192, 170), "2. Still up to date?",
             [("small", "a fingerprint of each"), ("small", "document is kept with"),
              ("small", "the set: a change is"), ("small", "named; --regenerate"),
              ("small", "writes golden-v2.json")]),
        (judge_css, judge_svg),
    ]


def bottom_row(n):
    """What is trusted, the score, the next run; returns [(css, svg)]."""
    notice = [("small", line) for line in textwrap.wrap(n["notice"], 44)]
    return [
        card("trust", 5.1, ("neutral", 30, 316, 330, 150), "4. It says what it trusts", notice),
        card("score", 6.3, ("search", 390, 316, 260, 150), "5. Your RAG is scored",
             [("small", f"on the {n['used']} judged questions:"),
              ("small", "every stage, with ranges"), ("mono-s", "rag_report.json + .md")]),
        card("again", 7.5, ("neutral", 680, 316, 250, 150), "Next time",
             [("small", "the same command:"), ("small", "the set and its verdicts"),
              ("small", "come back from the cache;"), ("small", "only your RAG runs")]),
    ]


def render():
    """Return the full SVG text."""
    n = auto_numbers()
    parts = top_row(n) + bottom_row(n)
    body = ['<text class="title" x="30" y="44">One command: from your documents to a scored '
            'RAG</text>', f'<text class="mono" x="30" y="70">{COMMAND}</text>']
    for points in ([(202, 181), (220, 181)], [(426, 181), (444, 181)],
                   [(642, 181), (660, 181)], [(797, 268), (797, 292), (195, 292), (195, 312)],
                   [(362, 391), (386, 391)], [(652, 391), (676, 391)]):
        body += arrow(points)
    for _, svg in parts:
        body += svg
    body.append('<text class="small" x="30" y="510">Real numbers: recipe 8 of the cookbook, '
                f'{len(n["documents"])} policies, replayed from its recorded run '
                '(local models through Ollama).</text>')
    desc = (f"{COMMAND}: golden.json is used again, or written by {WRITER} and {CHECKER} "
            f"({n['kept']} records); the documents are compared with the fingerprints kept "
            f"with the set; {JUDGE} and {REVIEWER} judge it blind ("
            + ", ".join(f"{k} {v}" for k, v in n["status"].items())
            + f"); it says what it trusts ({n['notice']}) and scores the RAG on the "
            f"{n['used']} judged questions.")
    return frame(SIZE, "rag-titan evaluate --auto: one command", desc,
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
