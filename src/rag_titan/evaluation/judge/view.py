"""
What a judge sees of one golden record: built by code, the same text on every run.

    view = judge_view(record, code_checks(record, documents, brief), index, brief)
    text = render_view(view)          # the user message of the judge prompt

The judge sees the question, the expected answer split into numbered claims (claims.py), the
numbered required facts, the evidence quotes, the numbered passages (first the ones holding
the evidence, then the best other ones by BM25), the brief when "fits_brief" is open, what code
already noticed, and the JSON keys of the checks code left open. Nothing else: never the
verdict of another judge. "Is the question clear?" is not in it: clarity.py asks it apart.
"""

import json

from rag_titan.evaluation.brief import SECTIONS
from rag_titan.evaluation.judge.claims import split_claims
from rag_titan.evaluation.judge.prompts import REPLY
from rag_titan.evaluation.judge.rules import CHECKS

OTHER_PASSAGES = 5               # beside the evidence, for "is there one right answer?"
UNANSWERABLE_PASSAGES = 20       # an unanswerable question: is it really not answered?
# the reply keys each open check needs
KEYS = {"correctness": ("claims", "answers_question"), "faithfulness": ("claims",),
        "completeness": ("facts", "missing_key_facts"), "evidence_fit": ("evidence_proves",),
        "answerable": ("answerable",), "single_answer": ("single_answer",),
        "clear_question": (), "fits_brief": ("brief",)}   # clear: asked apart (clarity.py)
BRIEF_SECTIONS = ("purpose", "who", "how", "answers", "risks")
# small judges read Risks as the only topics allowed: say what "off" means
BRIEF_RULE = ("Risks say which mistakes hurt most; they do not rule out other topics. Say "
              "\"off\" only when the people of Who asks would not ask it, or it goes against "
              "the Purpose.")
PLAIN = "a judge "          # an open reason that only says who decides is not a note


def judge_view(record, code, index, brief=None):
    """
    Return the view of a record: {"id", "question", "answer", "claims", "facts", "quotes",
    "passages", "brief", "notes", "open", "keys"}.

    Args:
        record: one golden record.
        code: its code_checks() result.
        index: a PassageIndex of the documents' passages (verify/index.py).
        brief: the loaded brief, or None.
    """
    open_checks = [name for name in CHECKS if code["checks"][name]["outcome"] == "open"]
    keys = [key for name in open_checks for key in KEYS[name]]
    answerable = record.get("answerable", True) is not False
    return {"id": record.get("id"), "question": record.get("question") or "",
            "answer": (record.get("expected_answer") or "") if answerable else "",
            "claims": split_claims(record.get("expected_answer")) if answerable else [],
            "facts": list(record.get("required_facts") or []) if answerable else [],
            "quotes": [_quote(item) for item in record.get("expected_evidence") or []],
            "passages": _passages(record, index, answerable, open_checks),
            "brief": _brief_lines(brief) if "fits_brief" in open_checks else [],
            "notes": [f"{name}: {code['checks'][name]['reason']}" for name in open_checks
                      if not code["checks"][name]["reason"].startswith(PLAIN)],
            "open": open_checks, "keys": list(dict.fromkeys(keys))}


def render_view(view):
    """
    Return the judge's user message for a view: the record, then the template to fill.

    Args:
        view: a judge_view() result.
    """
    return render_record(view) + "\n\n" + template(view)


def render_record(view):
    """
    Return the record part of a view, as every judge and the adjudicator read it.

    Args:
        view: a judge_view() result.
    """
    parts = [f"QUESTION: {view['question']}"]
    if view["answer"]:
        parts.append(f"EXPECTED ANSWER: {view['answer']}")
    else:
        parts.append("EXPECTED ANSWER: none (the record says the documents do not answer it)")
    parts += _numbered("CLAIMS OF THE EXPECTED ANSWER", view["claims"])
    parts += _numbered("REQUIRED FACTS", view["facts"])
    if view["quotes"]:
        parts.append("EVIDENCE QUOTES:\n" + "\n".join(f'- "{quote}"' for quote in view["quotes"]))
    if view["passages"]:
        parts.append("PASSAGES:\n" + "\n\n".join(
            f"[{item['n']}]{' (evidence)' if item['evidence'] else ''} {item['text']}"
            for item in view["passages"]))
    if view["brief"]:
        parts.append("BRIEF (what the user wants to test):\n" + "\n".join(view["brief"])
                     + "\n" + BRIEF_RULE)
    if view["notes"]:
        parts.append("NOTES FROM THE CODE CHECKS:\n" + "\n".join(f"- {n}" for n in view["notes"]))
    return "\n\n".join(parts)


def template(view):
    """
    The JSON for the judge to fill, last in the message (small models forget a format given
    far above), with the labels each key allows.

    Args:
        view: a judge_view() result.
    """
    shape, legend = {}, []
    for key in view["keys"]:
        labels, _, names_passage = REPLY[key]
        if key in ("claims", "facts"):
            shape[key] = [{"n": n, "label": "", "quote": ""}
                          for n in range(1, len(view[key]) + 1)]
        elif key == "missing_key_facts":
            shape[key] = []
            legend.append(f'{key}: a list of {{"fact": "...", "quote": "..."}}, [] when none')
            continue
        else:
            shape[key] = ({"label": "", "quote": "", "passage": 0} if names_passage
                          else {"label": "", "reason": ""})
        legend.append(f"{key}: {' or '.join(labels)}")
    return ("Fill in this JSON object and reply with it only. Every quote is copied exactly "
            "from a passage.\n" + json.dumps(shape) + "\nLabels: " + "; ".join(legend))


def _passages(record, index, answerable, open_checks):
    """The numbered passages: the evidence ones first, then the best others by BM25."""
    gold = sorted(index.gold(record)) if answerable else []
    wanted = 0
    if not answerable:
        wanted = UNANSWERABLE_PASSAGES
    elif {"single_answer", "answerable"} & set(open_checks):
        wanted = OTHER_PASSAGES
    query = f"{record.get('question') or ''} {record.get('expected_answer') or ''}"
    others = [] if not wanted else [
        number for number, _ in index.bm25.search(query, wanted + len(gold))
        if number not in gold][:wanted]
    return [{"n": place, "id": index.passages[number]["id"],
             "text": index.passages[number]["text"], "evidence": number in gold}
            for place, number in enumerate(gold + others, start=1)]


def _quote(item):
    """The text of one evidence item (a quote, or a span with its quote)."""
    return item.get("quote", "") if isinstance(item, dict) else str(item)


def _brief_lines(brief):
    """The brief's changed sections that a judge compares a question with."""
    if not brief:
        return []
    lines = [f"- {SECTIONS[key]}: {brief['changed'][key]}" for key in BRIEF_SECTIONS
             if key in brief["changed"]]
    return lines + ([f"- Notes: {brief['notes']}"] if brief["notes"] else [])


def _numbered(title, items):
    """A numbered block, or nothing for no items."""
    if not items:
        return []
    return [f"{title}:\n" + "\n".join(f"{n}. {item}" for n, item in enumerate(items, start=1))]
