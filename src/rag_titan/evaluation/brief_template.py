"""
The default brief, and the brief file you edit.

    write_brief_file("golden-brief.md", files=["docs/"])   # the default + your headings
    print(DEFAULT_BRIEF)

The headings of your documents are listed under Focus by code (no model): keep the topics you
care about most and delete the rest. A brief left as it is changes nothing (see brief.py).
"""

from pathlib import Path

from rag_titan.evaluation.brief import DEFAULT_TEXTS
from rag_titan.evaluation.brief_match import HEADING

_TEMPLATE = f"""# Golden set brief
<!-- Tell rag-titan what you want to test. Only what you change is used. -->

## Purpose
{DEFAULT_TEXTS["purpose"]}

## Who asks
{DEFAULT_TEXTS["who"]}

## Focus
<!-- the topics you care about most, one per line: most questions come from them.
     A heading covers everything under it. Delete the ones you do not care about. -->
{{focus}}
## Skip
<!-- documents or headings no question should come from, one per line -->

## How they ask
{DEFAULT_TEXTS["how"]}

## Answers should
{DEFAULT_TEXTS["answers"]}

## Risks
<!-- mistakes that would hurt most if the assistant made them -->
{DEFAULT_TEXTS["risks"]}

## Out of scope
<!-- things people ask that these documents do not answer, one per line -->
"""


def brief_text(texts=None):
    """
    Return the default brief, with the headings of the documents listed under Focus.

    Args:
        texts: {doc_id: text} of your documents, or None.
    """
    lines = []
    for doc_id, text in sorted((texts or {}).items()):
        lines.append(f"<!-- {doc_id} -->")
        for match in HEADING.finditer(text):
            indent = "  " * (len(match.group(1)) - 1)
            lines.append(f"{indent}- {match.group(2).strip()}")
    focus = "\n".join(lines) + "\n" if lines else ""
    return _TEMPLATE.replace("{focus}\n", focus)


DEFAULT_BRIEF = brief_text()


def write_brief_file(path, texts=None, force=False):
    """
    Write the brief file to edit; return its path. An existing file is kept unless force.

    Args:
        path: where to write it, e.g. "golden-brief.md".
        texts: {doc_id: text} of your documents, to list their headings under Focus.
        force: overwrite an existing file.
    """
    path = Path(path)
    if path.exists() and not force:
        raise ValueError(f"{path} already exists; edit it, or add --force to start again")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(brief_text(texts), encoding="utf-8")
    return path
