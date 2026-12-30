"""Drawing parts shared by the golden diagrams (make_golden_flow.py, make_judge_flow.py,
make_auto_flow.py).

Every card and arrow is always shown, so any frame (and a viewer that does not animate) shows
the whole diagram. A blue outline lights the cards in order, so the flow reads step by step;
with "reduce motion" it is off (the style of brief_flow_parts.py).
"""

from xml.sax.saxutils import escape

from brief_flow_parts import STYLE as BRIEF_STYLE
from brief_flow_parts import glow_at, outline

STYLE = BRIEF_STYLE + """
.mono-s { font: 11.5px ui-monospace, SFMono-Regular, Menlo, monospace; fill: #0f172a; }
.count { font: 700 26px system-ui, -apple-system, "Segoe UI", sans-serif; fill: #0f172a; }
.pass { fill: #dcfce7; stroke: #16a34a; } .fix { fill: #ffedd5; stroke: #ea580c; }
.unsure { fill: #f1f5f9; stroke: #94a3b8; }
.edge { font: 600 12px system-ui, -apple-system, "Segoe UI", sans-serif; fill: #475569; }
"""
CHIP_COLORS = {"pass": "pass", "fix": "fix", "unsure": "unsure"}


def card(name, start, box, title, lines):
    """
    One card whose outline lights up at start; returns (css, svg lines).

    Args:
        name: a css-safe name, unique in the image.
        start: second of the loop its outline lights up.
        box: (css class, x, y, width, height).
        title: the bold first line.
        lines: [(css class, text)] under the title, 18 px apart.
    """
    kind, x, y, width, height = box
    svg = ["<g>",
           f'<rect class="{kind}" x="{x}" y="{y}" width="{width}" height="{height}" rx="12"/>',
           outline(name, x, y, width, height),
           f'<text class="label" x="{x + 14}" y="{y + 26}">{escape(title)}</text>']
    for i, (css, text) in enumerate(lines):
        svg.append(f'<text class="{css}" x="{x + 14}" y="{y + 50 + i * 18}">{escape(text)}</text>')
    return glow_at(name, start), svg + ["</g>"]


def chips(x, y, counts):
    """
    Status chips side by side ("pass 5", "fix 3", ...); returns svg lines.

    Args:
        x: left edge of the first chip.
        y: top of the chips.
        counts: {status: count}.
    """
    svg = []
    for status, count in counts.items():
        text = f"{status} {count}"
        width = 22 + len(text) * 7.4
        svg += [f'<rect class="{CHIP_COLORS.get(status, "unsure")}" x="{x:.0f}" y="{y}" '
                f'width="{width:.0f}" height="26" rx="13"/>',
                f'<text class="chip" x="{x + 11:.0f}" y="{y + 18}">{escape(text)}</text>']
        x += width + 8
    return svg


def arrow(points, label=None, at=None):
    """
    A moving dashed arrow through points; returns svg lines.

    Args:
        points: [(x, y), ...] the path goes through, the arrow head on the last.
        label: a short text on the arrow, or None.
        at: (x, y) of the label.
    """
    path = "M" + " L".join(f"{x} {y}" for x, y in points)
    svg = [f'<path class="flow" d="{path}" marker-end="url(#arrow)"/>']
    if label:
        svg.append(f'<text class="edge" x="{at[0]}" y="{at[1]}">{escape(label)}</text>')
    return svg


def frame(size, title, desc, css, body):
    """
    The whole SVG document around the body.

    Args:
        size: (width, height).
        title: the title of the image, for screen readers.
        desc: what the image shows, in words.
        css: the extra css (the outlines' animations).
        body: the svg lines inside.
    """
    width, height = size
    inner = "\n  ".join(body)
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}"
     width="{width}" height="{height}" role="img" aria-labelledby="title desc">
  <title id="title">{escape(title)}</title>
  <desc id="desc">{escape(desc)}</desc>
  <defs>
    <style>{STYLE + css}</style>
    <marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7"
            orient="auto-start-reverse"><path d="M0 0 L10 5 L0 10 z" fill="#64748b"/></marker>
  </defs>
  <rect class="bg" x="0.5" y="0.5" width="{width - 1}" height="{height - 1}" rx="16"/>
  {inner}
</svg>
"""
