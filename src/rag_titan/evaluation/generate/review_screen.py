"""
One golden question on the screen, and editing its answer: shared by review and audit.

    print(screen(record, 3, 12))
    changed = edit_answer(record, input, print)    # None when the person's edit is not usable
    judge_status(record)                           # "pass", "fix", "unsure" or None
"""

from rag_titan.evaluation.generate.review_keys import key_lines, prune_keys

SHOWN_QUOTE = 160


def screen(record, number, total):
    """The text that shows one record: what to check and what the checks found."""
    validation = record.get("validation") if isinstance(record.get("validation"), dict) else {}
    about = [record.get("task_type"), record.get("difficulty")]
    if isinstance(validation.get("confidence"), (int, float)):
        about.append(f"confidence {validation['confidence']:.2f}")
    lines = [f"\n[{number}/{total}] {record['id']}  " + " · ".join(str(a) for a in about if a)]
    if record.get("note"):
        lines.append(f"  Look at: {record['note']}")
    lines.append(f"  Question: {record['question']}")
    if record.get("answerable") is False:
        lines.append("  Answer:   (none: the documents should not answer it)")
    else:
        lines.append(f"  Answer:   {record.get('expected_answer')}")
        lines.append(f"  Facts:    {'; '.join(record.get('required_facts') or []) or '-'}")
        lines += key_lines(record)
    lines += _judge_lines(validation.get("judge"))
    for title, key in (("Evidence", "expected_evidence"), ("Also in", "alternative_evidence"),
                       ("Conflict", "conflicting_evidence")):
        lines += [f"  {title}: {_place(item)}" for item in record.get(key) or []]
    lines.append("  Is it true that no document answers it?" if record.get("answerable") is False
                 else "  Is the answer right, complete, and backed by the evidence?")
    return "\n".join(lines)


def edit_answer(record, ask, show):
    """
    Ask for a new answer and facts (Enter keeps each); return the edited record, or None.
    Answer keys that no longer fit the new answer and facts are dropped (prune_keys).

    Args:
        record: an answerable golden question.
        ask: a function like input(): shows a prompt, returns the typed line.
        show: a function like print().
    """
    old_facts = record.get("required_facts") or []
    answer = ask("  New answer (Enter keeps it): ").strip() or record.get("expected_answer")
    typed = ask("  Required facts, separated by ';' (Enter keeps them): ").strip()
    facts = [fact.strip() for fact in typed.split(";") if fact.strip()] if typed else old_facts
    if not answer:
        show("  The answer cannot be empty: nothing was changed.")
        return None
    missing = [fact for fact in facts if fact.lower() not in answer.lower()]
    if missing:
        show(f"  Every required fact must be written in the answer; missing: "
             f"{', '.join(missing)}. Nothing was changed.")
        return None
    return prune_keys({**record, "expected_answer": answer, "required_facts": facts})


def judge_status(record):
    """The golden judge's status of the record ("pass", "fix", "unsure"), or None."""
    validation = record.get("validation") if isinstance(record.get("validation"), dict) else {}
    judge = validation.get("judge")
    return judge.get("status") if isinstance(judge, dict) else None


def _judge_lines(judge):
    """The judge's verdict and reasons, or nothing when it has not judged the record."""
    if not isinstance(judge, dict) or not judge.get("status"):
        return []
    score = judge.get("score")
    shown = f" (score {score:.2f})" if isinstance(score, (int, float)) else ""
    lines = [f"  Judge:    {judge['status']}{shown}"]
    for reason in judge.get("reasons") or []:
        lines.append(f"    - {reason.get('check')}: {str(reason.get('reason'))[:SHOWN_QUOTE]}")
    return lines


def _place(item):
    """Where an evidence item is, and its words: a span dict or a plain quote."""
    if not isinstance(item, dict):
        return repr(str(item)[:SHOWN_QUOTE])
    where = f"{item.get('doc_id')}@{item.get('start')}-{item.get('end')}"
    text = f" {item['quote'][:SHOWN_QUOTE]!r}" if item.get("quote") else ""
    answer = f" -> answers {item['answer'][:80]!r}" if item.get("answer") else ""
    return where + text + answer
