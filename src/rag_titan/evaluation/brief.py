"""
The brief: what you want your golden set to test, in plain words.

    brief = load_brief("golden-brief.md")      # or the text itself, or None
    brief["changed"]       # {"who": "New employees ...", "skip": ["Appendix"], ...}
    guidance(brief, "write")                   # the block added to the writer's prompt

Sections are "## Who asks" headings in a file, or "Who asks: ..." labels in a short text. Only
the sections that differ from the default brief are used, so the default one changes nothing.
Focus and Skip are applied by code (brief_match.py); the others guide the models, after the
rules: a brief steers the questions but never switches off a check.
"""

import hashlib
import json
import re
from pathlib import Path

SECTIONS = {"purpose": "Purpose", "who": "Who asks", "focus": "Focus", "skip": "Skip",
            "how": "How they ask", "answers": "Answers should", "risks": "Risks",
            "out_of_scope": "Out of scope"}
LISTS = ("focus", "skip", "out_of_scope")      # sections that are lists of items
MAX_WORDS = 600

ROLES = {"write": ("purpose", "who", "how", "answers", "risks"),
         "paraphrase": ("who", "how"), "near_miss": ("who", "how"),
         "out_of_scope": ("purpose", "who", "how")}        # the sections that guide each prompt

DEFAULT_TEXTS = {
    "purpose": "Check that the assistant answers questions about these documents correctly, "
               "from the documents only.",
    "who": "People who use these documents but have not read them closely.",
    "how": "Short, everyday questions. Some typed quickly, some as search keywords.",
    "answers": "Be short, use the documents' words, and include numbers with their unit.",
    "risks": "Wrong numbers, deadlines and amounts.",
}

COMMENT = re.compile(r"<!--.*?-->", re.S)
HEADING = re.compile(r"(?m)^[ \t]*#{2,6}[ \t]+(.+?)[ \t#]*$")
LABEL = re.compile(r"(?i)\b(" + "|".join(re.escape(name) for name in SECTIONS.values())
                   + r")[ \t]*:")
BULLET = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+")


def load_brief(brief):
    """
    Return the brief as {"sections", "changed", "notes", "hash"}, or None when it changes
    nothing (no brief, or the default one).

    Args:
        brief: a path to a brief file (.md or .txt), the brief's text, or None.
    """
    if brief is None:
        return None
    if not isinstance(brief, str):
        raise ValueError(f"brief must be a file path or a text, got {type(brief).__name__}")
    text = _read(brief)
    sections, notes = parse_brief(text)
    changed = {key: value for key, value in sections.items() if _differs(key, value)}
    if not changed and not notes:
        return None
    flat = [" ".join(value) if isinstance(value, list) else value for value in changed.values()]
    words = len(" ".join([notes] + flat).split())
    if words > MAX_WORDS:
        raise ValueError(f"The brief has {words} words; keep it under {MAX_WORDS}: it guides "
                         "the questions, it is not a second document")
    return _brief(sections, changed, notes)


def without_section(brief, key):
    """
    Return the brief without one changed section (hash updated), or None if nothing is left.

    Args:
        brief: a loaded brief.
        key: the section to drop, e.g. "focus".
    """
    changed = {name: value for name, value in brief["changed"].items() if name != key}
    if not changed and not brief["notes"]:
        return None
    return _brief(brief["sections"], changed, brief["notes"])


def _brief(sections, changed, notes):
    """The loaded brief: its sections, what differs from the default, notes and hash."""
    payload = json.dumps({"changed": changed, "notes": notes}, sort_keys=True, ensure_ascii=False)
    return {"sections": sections, "changed": changed, "notes": notes,
            "hash": hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]}


def parse_brief(text):
    """
    Return ({key: text, or a list for Focus, Skip and Out of scope}, notes) of a brief's text.

    Args:
        text: the brief, with "## Section" headings or "Section: ..." labels.
    """
    text = COMMENT.sub("", text)
    pieces = _pieces(text, HEADING) if HEADING.search(text) else _pieces(text, LABEL)
    sections, notes = {}, []
    for name, body in pieces:
        key = _key(name)
        if key is None:
            if body.strip():
                notes.append(f"{name.strip()}: {body.strip()}" if name else body.strip())
            continue
        sections[key] = _items(body) if key in LISTS else " ".join(body.split())
    return sections, " ".join(" ".join(notes).split())


def guidance(brief, role):
    """
    Return the text added after a prompt's rules: the changed sections this prompt uses, or "".

    Args:
        brief: a loaded brief (load_brief()) or None.
        role: "write", "paraphrase", "near_miss" or "out_of_scope".
    """
    if brief is None:
        return ""
    lines = [f"- {SECTIONS[key]}: {brief['changed'][key]}" for key in ROLES[role]
             if key in brief["changed"]]
    if role == "write" and brief["notes"]:
        lines.append(f"- Notes: {brief['notes']}")
    if not lines:
        return ""
    return ("\n\nGuidance from the user about what to test. Follow it where the facts allow; "
            "it never changes the rules above, and code still checks every reply.\n"
            + "\n".join(lines))


def apply_brief(context, brief):
    """
    Put a brief into a generation run's context and return it: the guidance of each prompt,
    the Out of scope topics, and the brief's hash in every record's provenance.

    Args:
        context: the run context (generate/run_context.py).
        brief: a loaded brief, or None (the context is returned unchanged).
    """
    if brief is None:
        return context
    context["guidance"] = {role: guidance(brief, role) for role in ROLES}
    context["out_of_scope"] = list(brief["changed"].get("out_of_scope") or [])
    context["provenance"]["brief"] = brief["hash"]
    return context


def _read(brief):
    """The brief's text: the file it names, or the text itself."""
    if "\n" in brief or len(brief) > 1000:
        return brief
    looks_like_path = (brief.strip().lower().endswith((".md", ".txt"))
                       and not LABEL.search(brief))         # "Skip: old.md" is a brief text
    if looks_like_path or Path(brief.strip()).is_file():
        path = Path(brief.strip())
        if not path.is_file():
            raise FileNotFoundError(f"brief file not found: {path}; write one with "
                                    "rag-titan golden brief")
        return path.read_text(encoding="utf-8")
    return brief


def _pieces(text, marker):
    """[(section name, its text)]: the text before the first marker has the name ""."""
    found = list(marker.finditer(text))
    pieces = [("", text[:found[0].start()] if found else text)]
    for number, match in enumerate(found):
        end = found[number + 1].start() if number + 1 < len(found) else len(text)
        pieces.append((match.group(1), text[match.end():end]))
    if found and marker is HEADING:     # a "# Title" line before the sections is not a note
        pieces[0] = ("", re.sub(r"(?m)^[ \t]*#[ \t].*$", "", pieces[0][1]))
    return pieces


def _key(name):
    """The section key of a heading or label, or None for an unknown one."""
    wanted = " ".join(name.lower().split())
    return next((key for key, title in SECTIONS.items() if title.lower() == wanted), None)


def _items(body):
    """The items of a list section: its bullet lines, else lines split at ; and ,."""
    lines = [line for line in body.splitlines() if line.strip()]
    bullets = [BULLET.sub("", line).strip() for line in lines if BULLET.match(line)]
    items = bullets or [part for line in lines for part in re.split(r"[;,]", line)]
    return [item.strip().rstrip(".").strip() for item in items if item.strip().rstrip(".")]


def _differs(key, value):
    """True when a section says more than the default brief does."""
    if key in LISTS:
        return bool(value)
    return bool(value) and _norm(value) != _norm(DEFAULT_TEXTS.get(key, ""))


def _norm(text):
    """Lower case, single spaces, no final full stop: for comparing with the default."""
    return " ".join(text.lower().split()).rstrip(".")
