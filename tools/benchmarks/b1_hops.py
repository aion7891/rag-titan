"""
Score the B1 questions that need several passages, and the style rewrites, by code.

    numbers = score_linked(records, documents, truth)
    numbers["multi_hop_valid"]       # (right, total)
    numbers["comparison_ok"]         # (right, total)
    numbers["rewrites_kept"]         # (right, total)

A multi-hop record is valid when its evidence is a planted bridge (a designer sentence and a
sentence of that designer's page), its answer holds the page's value, and its question does
not name the designer (else the page alone answers it). Two more hops are valid when the truth
makes their answer unique: an attribute hop ("the projector that costs 375 euros" -> its
weight: no other projector costs 375 euros, the question does not name it, the answer holds the
weight) and a same-value hop ("the item with the same price as the Ostrik F6": only these two
products have that price, the answer names the other). No hop is valid on a changed copy.
A comparison is right when its evidence
holds the same attribute of two different products and its answer holds both values. A
rewrite is kept when its original is in the set and the answer, evidence and required facts
did not change.
"""

from b1_score import facts_of_span, has_value

KEPT = ("expected_answer", "expected_evidence", "required_facts")


def matched_facts(record, documents, facts_by_doc):
    """(the planted facts the spans hold, True when every span holds one)."""
    matched, every = [], True
    for span in record.get("expected_evidence") or []:
        holding = [fact for fact, holds in facts_of_span(span, documents, facts_by_doc) if holds]
        every = every and bool(holding)
        matched += holding
    return matched, every and bool(matched)


def multi_hop_row(record, documents, facts_by_doc, true_values=None):
    """
    {"valid", "bridge", "why"} of one multi-hop record.

    Args:
        record: a multi-hop record.
        documents: {doc_id: text} of the corpus.
        facts_by_doc: {doc_id: [planted facts]}.
        true_values: {(entity, attribute): values} of the sheets (true_values_of()); None
            checks planted bridges only.
    """
    matched, evidence_ok = matched_facts(record, documents, facts_by_doc)
    if evidence_ok and true_values is not None and any(
            true_values.get((f["entity"], f["attribute"]), f["values"]) != f["values"]
            for f in matched):
        return {"valid": False, "bridge": None, "why": "it is built on a changed copy"}
    designers = [f for f in matched if f["attribute"] == "designer"]
    pages = [f for f in matched if f.get("person")]
    pair = [(d, p) for d in designers for p in pages if p["entity"] == d["values"][0]]
    if evidence_ok and not pair and true_values is not None:
        return unique_hop(record, documents, facts_by_doc, true_values)
    if not evidence_ok or not pair:
        return {"valid": False, "bridge": None, "why": "the evidence is not a planted bridge"}
    designer, page = pair[0]
    person = page["entity"]
    if person.lower() in record["question"].lower():
        return {"valid": False, "bridge": person,
                "why": "the question names the designer: the page alone answers it"}
    if not all(has_value(value, record.get("expected_answer", "")) for value in page["values"]):
        return {"valid": False, "bridge": person, "why": "the answer misses the page's value"}
    return {"valid": True, "bridge": person, "why": f"{designer['entity']} -> {person}"}


def unique_hop(record, documents, facts_by_doc, true_values):
    """{"valid", "bridge", "why"} of an attribute hop or a same-value hop (see the top)."""
    spans = record["expected_evidence"]
    first = [f for f, holds in facts_of_span(spans[0], documents, facts_by_doc) if holds]
    last = [f for f, holds in facts_of_span(spans[-1], documents, facts_by_doc) if holds]
    question, answer = record["question"].lower(), record.get("expected_answer", "")
    for one in first:
        for other in last:
            if one["entity"] == other["entity"] and one["attribute"] != other["attribute"]:
                kind = one["entity"].split()[-1]
                alike = {e for (e, a), v in true_values.items() if a == one["attribute"]
                         and v == one["values"] and e.split()[-1] == kind}
                if alike == {one["entity"]} and one["entity"].lower() not in question \
                        and all(has_value(value, answer) for value in other["values"]):
                    return {"valid": True, "bridge": one["attribute"],
                            "why": f"{one['attribute']} -> {other['attribute']}"}
            if one["entity"] != other["entity"] and one["attribute"] == other["attribute"] \
                    and one["values"] == other["values"]:
                alike = {e for (e, a), v in true_values.items() if a == one["attribute"]
                         and v == one["values"]}
                if alike == {one["entity"], other["entity"]} and \
                        other["entity"].lower() in answer.lower():
                    return {"valid": True, "bridge": one["attribute"],
                            "why": f"same {one['attribute']}: {other['entity']}"}
    return {"valid": False, "bridge": None,
            "why": "not a planted bridge, nor a hop with one possible answer"}


def true_values_of(truth):
    """{(entity, attribute): values} of the sheets and people pages (copies left out)."""
    return {(f["entity"], f["attribute"]): f["values"] for f in truth["facts"]
            if not f.get("copy_of")}


def comparison_row(record, documents, facts_by_doc):
    """{"ok", "why"} of one comparison record."""
    matched, evidence_ok = matched_facts(record, documents, facts_by_doc)
    answer = record.get("expected_answer", "")
    pairs = [(a, b) for a in matched for b in matched if a["attribute"] == b["attribute"]
             and a["entity"] != b["entity"]]
    if not evidence_ok or not pairs:
        return {"ok": False, "why": "the evidence is not one attribute of two products"}
    first, second = pairs[0]
    if not all(has_value(value, answer) for value in first["values"] + second["values"]):
        return {"ok": False, "why": "the answer misses a value it compares"}
    return {"ok": True, "why": f"{first['attribute']}: {first['entity']} / {second['entity']}"}


def rewrite_kept(record, by_id):
    """True when a rewrite kept its original's labels."""
    source = by_id.get((record.get("provenance") or {}).get("variant_of"))
    return source is not None and source["question"] != record["question"] and all(
        source.get(key) == record.get(key) for key in KEPT)


def score_linked(records, documents, truth):
    """Return {"rows", "numbers"} for the multi-hop, comparison and rewritten records."""
    facts_by_doc = {}
    for fact in truth["facts"]:
        facts_by_doc.setdefault(fact["doc_id"], []).append(fact)
    by_id = {record["id"]: record for record in records}
    true_values = true_values_of(truth)
    rows, hops, comparisons, rewrites = [], [], [], []
    for record in records:
        if record.get("style", "natural") != "natural":
            rewrites.append(rewrite_kept(record, by_id))
        if record.get("task_type") == "multi_hop":
            hops.append(multi_hop_row(record, documents, facts_by_doc, true_values))
            rows.append({"id": record["id"], "question": record["question"], **hops[-1]})
        elif record.get("task_type") == "comparison":
            comparisons.append(comparison_row(record, documents, facts_by_doc))
            rows.append({"id": record["id"], "question": record["question"], **comparisons[-1]})
    return {"rows": rows, "numbers": {
        "multi_hop_valid": (sum(row["valid"] for row in hops), len(hops)),
        "comparison_ok": (sum(row["ok"] for row in comparisons), len(comparisons)),
        "rewrites_kept": (sum(rewrites), len(rewrites))}}
