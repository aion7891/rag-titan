"""The parts of the brief diagram (make_brief_flow.py): the brief, three lanes, the end.

Each lane fades in after the one before; with "reduce motion" everything is shown at once.
"""

from xml.sax.saxutils import escape

from rag_titan.evaluation.generate.plan import FOCUS_SHARE

LOOP = 12.0                      # seconds of one animation loop
CODE_SECTIONS = ("Focus", "Skip", "Out of scope")

STYLE = """
.bg { fill: #ffffff; stroke: #e2e8f0; }
.title { font: 700 22px system-ui, -apple-system, "Segoe UI", sans-serif; fill: #0f172a; }
.sub { font: 12.5px ui-monospace, SFMono-Regular, Menlo, monospace; fill: #475569; }
.label { font: 600 15px system-ui, -apple-system, "Segoe UI", sans-serif; fill: #0f172a; }
.small { font: 12.5px system-ui, -apple-system, "Segoe UI", sans-serif; fill: #475569; }
.mono { font: 12px ui-monospace, SFMono-Regular, Menlo, monospace; fill: #0f172a; }
.code-h { font: 700 12px ui-monospace, SFMono-Regular, Menlo, monospace; fill: #0891b2; }
.llm-h { font: 700 12px ui-monospace, SFMono-Regular, Menlo, monospace; fill: #b45309; }
.chip { font: 600 12.5px system-ui, -apple-system, "Segoe UI", sans-serif; fill: #0f172a; }
.skipped { fill: #94a3b8; text-decoration: line-through; }
.neutral, .search, .llm { stroke-width: 1.5; }
.neutral { fill: #f8fafc; stroke: #94a3b8; } .search { fill: #ecfeff; stroke: #06b6d4; }
.llm { fill: #fffbeb; stroke: #f59e0b; }
.flow { fill: none; stroke: #64748b; stroke-width: 2; stroke-dasharray: 6 5;
        animation: dash 0.9s linear infinite; }
@keyframes dash { to { stroke-dashoffset: -11; } }
@media (prefers-reduced-motion: reduce) {
  .flow, .anim { animation: none !important; opacity: 1 !important; }
}
"""


def show_at(name, start):
    """CSS that hides an element until start (seconds), then fades it in."""
    begin, end = 100 * start / LOOP, 100 * (start + 0.6) / LOOP
    return (f"@keyframes {name} {{ 0%, {begin:.1f}% {{ opacity: 0; }} "
            f"{end:.1f}%, 95% {{ opacity: 1; }} 100% {{ opacity: 0; }} }}\n"
            f".{name} {{ animation: {name} {LOOP}s infinite; }}\n")


def draw_brief(brief):
    """
    The brief file on the left: code sections in cyan, the writer's in amber.

    Args:
        brief: the brief's text.
    """
    svg = ['<rect class="neutral" x="30" y="96" width="300" height="380" rx="12"/>',
           '<text class="label" x="48" y="124">golden-brief.md</text>']
    for i, line in enumerate(brief.splitlines()):
        name = line[3:] if line.startswith("## ") else None
        css = "mono" if name is None else "code-h" if name in CODE_SECTIONS else "llm-h"
        svg.append(f'<text class="{css}" x="48" y="{150 + i * 17}">{escape(line)}</text>')
    svg += ['<rect class="search" x="48" y="430" width="12" height="12" rx="2"/>',
            '<text class="small" x="66" y="441">applied by code</text>',
            '<rect class="llm" x="180" y="430" width="12" height="12" rx="2"/>',
            '<text class="small" x="198" y="441">guides the writer</text>']
    return svg


def lane(index, kind, title, top, body):
    """One lane on the right, with the arrow from the brief; returns (css, svg)."""
    name = f"lane{index}"
    svg = [f'<path class="flow" d="M332 {top + 44} H362" marker-end="url(#arrow)"/>',
           f'<g class="anim {name}">',
           f'<rect class="{kind}" x="370" y="{top}" width="560" height="104" rx="12"/>',
           f'<text class="label" x="388" y="{top + 26}">{escape(title)}</text>',
           *body, '</g>']
    return show_at(name, 0.8 + index * 1.5), svg


def passage_lane(tags):
    """Lane 1: the documents Focus and Skip picked, by code."""
    words = {"skip": "Skip: no question from it", "rest": "the other questions",
             "focus": f"Focus: most questions ({FOCUS_SHARE:.0%})"}
    style = {"skip": ('fill="#f1f5f9" stroke="#94a3b8"', "chip skipped"),
             "focus": ('fill="#fff7ed" stroke="#f97316" stroke-width="2"', "chip"),
             "rest": ('fill="#ffffff" stroke="#cbd5e1"', "chip")}
    body = []
    for i, (doc_id, tag) in enumerate(tags):
        x = 388 + i * 178
        box, css = style[tag]
        body += [f'<rect x="{x}" y="138" width="168" height="50" rx="8" {box}/>',
                 f'<text class="{css}" x="{x + 12}" y="159">{escape(doc_id)}</text>',
                 f'<text class="small" x="{x + 12}" y="178">{escape(words[tag])}</text>']
    return lane(0, "search", "1. Code picks the passages (Focus, Skip)", 96, body)


def writer_lane(writer):
    """Lane 2: the lines added to the writing model's prompt."""
    body = [f'<text class="mono" x="388" y="{258 + i * 18}">{escape(line)}</text>'
            for i, line in enumerate(writer)]
    body.append(f'<text class="small" x="388" y="{258 + len(writer) * 18 + 4}">It never '
                'changes the rules: code still checks every reply.</text>')
    return lane(1, "llm", "2. The writer's prompt gets (Who asks, Risks, ...)", 214, body)


def scope_lane(topics):
    """Lane 3: the topics some unanswerable questions ask about."""
    body = ['<text class="small" x="388" y="376">up to half of the unanswerable questions '
            'ask about:</text>']
    x = 388
    for topic in topics:
        width = 24 + len(topic) * 7.6
        body += [f'<rect x="{x}" y="386" width="{width:.0f}" height="26" rx="13" '
                 'fill="#ffffff" stroke="#06b6d4"/>',
                 f'<text class="chip" x="{x + 12}" y="404">{escape(topic)}</text>']
        x += width + 10
    body.append('<text class="small" x="388" y="430">a model writes them; the checks drop any '
                'that a passage answers</text>')
    return lane(2, "search", "3. Code plans unanswerable questions (Out of scope)", 332, body)


def draw_end():
    """The checks and golden.json at the bottom; returns (css, svg)."""
    svg = ['<path class="flow" d="M650 438 V470" marker-end="url(#arrow)"/>',
           '<g class="anim end">',
           '<rect class="neutral" x="370" y="478" width="380" height="56" rx="12"/>',
           '<text class="label" x="388" y="502">4. The same checks as always</text>',
           '<text class="small" x="388" y="522">a brief never switches one off</text>',
           '<path class="flow" d="M752 506 H782" marker-end="url(#arrow)"/>',
           '<rect class="search" x="790" y="478" width="140" height="56" rx="12"/>',
           '<text class="label" x="810" y="512">golden.json</text>', '</g>',
           '<text class="small" x="30" y="520">The judge reads it too: with --brief,</text>',
           '<text class="small" x="30" y="538">evidence under Skip fails fits_brief.</text>']
    return show_at("end", 5.4), svg
