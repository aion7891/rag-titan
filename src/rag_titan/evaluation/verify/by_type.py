"""
Check 5 of the cascade: the test each question type needs.

    typed = check_by_type(verifier, record, index)
    typed["passed"]    # False sets the type factor to 0.6 (review at best)
    typed["record"]    # the record, reclassified when it is not the type it claims

| Type | Test |
| numeric | every number of the answer is also in the quotes |
| comparison, summary | the quotes of every evidence passage hold a required fact |
| multi_hop | no passage alone answers it: the round trip runs with each whole passage |

A multi-hop question that one passage answers alone is not multi-hop: a RAG that finds that one
passage has all it needs. It is kept as a one-passage question on that passage (its type is
confirmed again from the record), and waits for review: the passage answered with its whole
text, so a person checks that its quote is enough.
"""

from rag_titan.evaluation.generate.classify import confirm_type, numbers_in_evidence
from rag_titan.evaluation.stages.answer_metrics import fact_found
from rag_titan.evaluation.verify.answers import round_trip

CONTRIBUTING = ("comparison", "summary")


def check_by_type(verifier, record, index):
    """
    Return {"passed", "reclassified", "record", "note"} of check 5.

    Args:
        verifier: the checking model (a CachedLLM usually).
        record: a record that passed the round trip, with its confirmed type.
        index: the PassageIndex of the run.
    """
    kind = record.get("task_type")
    if kind == "numeric":
        passed = numbers_in_evidence(record)
        return _typed(passed, record, None if passed else "a number of the answer is not in the "
                                                          "quotes")
    if kind in CONTRIBUTING:
        missing = silent_passages(record, index)
        return _typed(not missing, record, None if not missing else
                      f"no required fact in the quotes of {', '.join(missing)}")
    if kind == "multi_hop":
        return _multi_hop(verifier, record, index)
    return _typed(True, record, None)


def _typed(passed, record, note, reclassified=False):
    """The result of check 5."""
    return {"passed": passed, "reclassified": reclassified, "record": record, "note": note}


def silent_passages(record, index):
    """The ids of the evidence passages whose quotes hold none of the required facts."""
    facts = record.get("required_facts") or []
    silent = []
    for number, spans in _by_passage(record, index):
        if not any(fact_found(fact, span["quote"]) for fact in facts for span in spans):
            silent.append(index.passages[number]["id"])
    return silent


def _multi_hop(verifier, record, index):
    """The round trip with each evidence passage alone; one that answers ends the multi-hop."""
    for number, spans in _by_passage(record, index):
        alone = {**record, "expected_evidence": [{"quote": index.passages[number]["text"]}]}
        if round_trip(verifier, alone)["agree"]:
            single = {**record, "expected_evidence": spans}
            single.pop("evidence_order", None)
            single["task_type"] = confirm_type({**single, "task_type": "fact"})
            return _typed(False, single, f"multi-hop: {index.passages[number]['id']} answers "
                                         f"it alone, so it is kept as a {single['task_type']} "
                                         "question on that passage", reclassified=True)
    return _typed(True, record, None)


def _by_passage(record, index):
    """[(passage number, its evidence spans)], in the order the spans first appear."""
    groups = {}
    for span in record.get("expected_evidence") or []:
        number = min(index.gold({"expected_evidence": [span]}), default=None)
        if number is not None:
            groups.setdefault(number, []).append(span)
    return list(groups.items())
