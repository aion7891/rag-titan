"""Draw docs/assets/images/golden-flow.svg: rag-titan makes golden data, start to end.

Usage: python tools/diagrams/make_golden_flow.py [--check]   (--check: fail if out of date)

Every number is real: recipe 8's run is replayed from its recorded replies (golden_replay.py):
gemma3:4b writes, qwen3:4b checks, gemma4:latest and gemma3:4b judge. No model runs.
"""

import sys
import textwrap
from pathlib import Path

from golden_flow_parts import arrow, card, chips, frame
from golden_replay import CHECKER, JUDGE, REVIEWER, WRITER, example, replay

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs" / "assets" / "images" / "golden-flow.svg"
SIZE = (960, 560)
DROPS = {"round trip": "round trip", "closed book": "closed book",
         "no unused fact of this kind in the passage": "no new fact", "code checks": "code checks"}


def flow_numbers():
    """Replay recipe 8; return the numbers the diagram shows."""
    numbers = replay()
    quality, judge = numbers["quality"], numbers["judge"]
    styles = quality["styles"]
    drops = sorted(quality["drop_reasons"].items(), key=lambda item: -item[1])
    return {"documents": numbers["documents"], "candidates": quality["candidates"],
            "dropped": quality["drop"], "kept": len(numbers["records"]),
            "natural": styles.get("natural", 0),
            "reworded": sum(n for style, n in styles.items() if style != "natural"),
            "drops": [(DROPS.get(name, name), count) for name, count in drops],
            "missing": example(numbers["records"])[1],
            "status": judge["status"], "decided_by": judge["decided_by"]}


def top_row(n):
    """Documents, writer, checker, golden.json; returns [(css, svg)]."""
    return [
        card("docs", 0.3, ("neutral", 30, 96, 200, 160), "Your documents",
             [("mono", name) for name in n["documents"]]
             + [("small", "+ a brief, if you like:"), ("small", "who asks, focus, skip")]),
        card("writer", 1.5, ("llm", 270, 96, 200, 160), "1. A model writes",
             [("mono", WRITER), ("small", f"{n['candidates']} candidate questions,"),
              ("small", "each with an answer and"), ("small", "the quote that proves it")]),
        card("checker", 2.7, ("llm", 510, 96, 200, 160), "2. Another model checks",
             [("mono", f"{CHECKER} + code checks")]
             + [("small", f"{name}: {count}") for name, count in n["drops"]]
             + [("small", f"{n['dropped']} dropped in all")]),
        card("golden", 3.9, ("search", 750, 96, 180, 160), "golden.json",
             [("small", ""), ("count", f"{n['kept']} records"), ("small", ""),
              ("small", f"{n['natural']} questions +"), ("small", f"{n['reworded']} reworded"),
              ("small", "each with its quote")]),
    ]


def bottom_row(n):
    """Judge, review, evaluate; returns [(css, svg)]."""
    decided = [f"{who} {count}" for who, count in n["decided_by"].items() if count]
    found = textwrap.wrap(f'a real one from this run: the answer left out "{n["missing"]}"', 40)
    judge_css, judge_svg = card(
        "judge", 5.3, ("llm", 30, 306, 280, 170), "3. Two more models judge it",
        [("small", f"code first, then {JUDGE} and"),
         ("small", f"{REVIEWER}, blind; an adjudicator"),
         ("small", "settles what they disagree on"),
         ("small", f"checks decided by: {decided[0]},"), ("small", " · ".join(decided[1:]))])
    judge_svg[-1:-1] = chips(44, 444, n["status"])
    return [
        (judge_css, judge_svg),
        card("review", 6.7, ("neutral", 340, 306, 280, 170), "4. A person reviews",
             [("mono-s", "rag-titan golden review golden.json"),
              ("small", f"the {n['status']['fix']} to fix come first, with reasons;")]
             + [("small", line) for line in found]),
        card("evaluate", 8.1, ("search", 650, 306, 280, 170), "5. Evaluate your RAG",
             [("mono-s", "rag-titan evaluate --golden"), ("mono-s", "  golden.json --files docs/"),
              ("mono-s", "  --require-validated judged"),
              ("small", "only judged or reviewed questions")]),
    ]


def render():
    """Return the full SVG text."""
    n = flow_numbers()
    parts = top_row(n) + bottom_row(n)
    body = ['<text class="title" x="30" y="44">Golden data: rag-titan writes it, checks it, '
            'judges it</text>',
            '<text class="sub" x="30" y="68">rag-titan golden --files docs/ --verifier-model '
            f'{CHECKER}   then   rag-titan golden judge golden.json</text>']
    for points in ([(232, 176), (266, 176)], [(472, 176), (506, 176)],
                   [(712, 176), (746, 176)], [(840, 258), (840, 282), (170, 282), (170, 302)],
                   [(312, 391), (336, 391)], [(622, 391), (646, 391)]):
        body += arrow(points)
    for _, svg in parts:
        body += svg
    body.append('<text class="small" x="30" y="530">Real numbers: recipe 8 of the cookbook, '
                f'{len(n["documents"])} policies, replayed from its recorded run '
                '(local models through Ollama).</text>')
    desc = (f"From {len(n['documents'])} documents, {WRITER} writes {n['candidates']} candidate "
            f"questions; {CHECKER} and code checks drop {n['dropped']}; golden.json keeps "
            f"{n['kept']}. {JUDGE} and {REVIEWER} judge them blind: "
            + ", ".join(f"{k} {v}" for k, v in n["status"].items())
            + ". A person reviews the rest, then rag-titan evaluate uses only judged records.")
    return frame(SIZE, "How rag-titan makes golden data", desc,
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
