"""
Score generated golden records against the B1 fact table, by code.

    scores = score_records(records, documents, truth)

An answerable record is right when its evidence points at a planted fact sentence that holds the
values (evidence precision) and its expected answer contains those values (answer precision).
An unanswerable record is valid when the product it names lacks the attribute it asks about.
When the attribute cannot be told from the wording, the record is listed for a person to check.
"""

import re

from b1_corpus import KINDS

# Words that show which attribute a question asks about.
ATTRIBUTE_WORDS = {
    "warranty": r"warrant", "weight": r"weigh|heavy|grams", "price": r"cost|price|euro",
    "battery": r"battery|charge", "assembly": r"assembl|factory|produced|manufactur",
    "designer": r"design", "case": r"\bcase\b|material|made of", "reset": r"\breset",
    "overheat": r"hot|heat|temperature", "refund": r"refund|return|money back|full price",
}


def has_value(value, text):
    """True when the value is in the text: a number as a whole number, other text as words."""
    if value.isdigit():
        return re.search(rf"(?<!\d){value}(?!\d)", text) is not None
    return " ".join(value.lower().split()) in " ".join(text.lower().split())


def facts_of_span(span, documents, facts_by_doc):
    """The planted facts whose sentence overlaps the span, with whether the span holds them."""
    text = documents[span["doc_id"]][span["start"]:span["end"]]
    found = []
    for fact in facts_by_doc.get(span["doc_id"], []):
        if span["start"] < fact["end"] and fact["start"] < span["end"]:
            found.append((fact, all(has_value(value, text) for value in fact["values"])))
    return found


def score_answerable(record, documents, facts_by_doc, entities):
    """{"evidence_ok", "answer_ok", "names_product", "facts"} of one answerable record."""
    matched, evidence_ok = [], True
    for span in record.get("expected_evidence") or []:
        found = facts_of_span(span, documents, facts_by_doc)
        holding = [fact for fact, holds in found if holds]
        evidence_ok = evidence_ok and bool(holding)
        matched += holding or [fact for fact, _ in found]
    answer = record.get("expected_answer", "")
    answer_ok = bool(matched) and all(has_value(value, answer)
                                      for fact in matched for value in fact["values"])
    named = any(fact["entity"].lower() in record["question"].lower() for fact in matched)
    doc_ids = {span["doc_id"] for span in record.get("expected_evidence") or []}
    named = named or any(doc_id in entities and entities[doc_id].lower()
                         in record["question"].lower() for doc_id in doc_ids)   # catalogs: none
    return {"evidence_ok": evidence_ok and bool(matched), "answer_ok": answer_ok,
            "names_product": named, "facts": [f"{f['doc_id']}:{f['attribute']}" for f in matched]}


def score_unanswerable(record, truth):
    """{"valid": True, False or None (a person must check), "why"} of one unanswerable record."""
    question = record["question"].lower()
    named = [doc_id for doc_id, entity in truth["entities"].items() if entity.lower() in question]
    if not named:
        # "Taskon H2 drone" when only a Taskon H2 scanner exists is a made-up product too
        kinds = "|".join(KINDS)
        codes = re.findall(rf"\b[A-Z][a-z]+ [A-Z]\d+(?: (?:{kinds})\b)?", record["question"])
        products = [entity.lower() for entity in truth["entities"].values()]
        if codes and not any(product.startswith(code.lower()) or code.lower().startswith(product)
                             for code in codes for product in products):
            return {"valid": True, "why": f"no product {codes[0]} exists"}
        return {"valid": None, "why": "names no product of the corpus"}
    rest = question.replace(truth["entities"][named[0]].lower(), " ")   # "heater" is no "heat"
    asked = [name for name, words in ATTRIBUTE_WORDS.items() if re.search(words, rest)]
    if not asked:
        return {"valid": True, "why": "asks about an attribute no sheet has"}
    absent = set(truth["absent"][named[0]])
    if all(name in absent for name in asked):
        return {"valid": True, "why": f"{', '.join(asked)} is absent from {named[0]}"}
    return {"valid": None, "why": f"{', '.join(asked)} is in {named[0]}: check the changed "
                                  "detail by hand"}


def score_records(records, documents, truth):
    """Score every record; return the per-record results and the B1 numbers."""
    facts_by_doc, rows = {}, []
    for fact in truth["facts"]:
        facts_by_doc.setdefault(fact["doc_id"], []).append(fact)
    for record in records:
        if record.get("answerable", True):
            result = score_answerable(record, documents, facts_by_doc, truth["entities"])
        else:
            result = score_unanswerable(record, truth)
        rows.append({"id": record["id"], "task_type": record["task_type"],
                     "question": record["question"], **result})
    return {"rows": rows, "numbers": numbers_of(rows)}


def share(rows, key):
    """(right, total) of the rows for a True/False key."""
    return sum(row[key] is True for row in rows), len(rows)


def numbers_of(rows):
    """
    Answer and evidence precision, product naming and unanswerable validity.

    Multi-hop records are left out: their answer need not repeat the bridge (the designer), so
    they have their own number (b1_hops.py).
    """
    answerable = [row for row in rows if "answer_ok" in row and row["task_type"] != "multi_hop"]
    unanswerable = [row for row in rows if "valid" in row]
    return {"answer_precision": share(answerable, "answer_ok"),
            "evidence_precision": share(answerable, "evidence_ok"),
            "names_product": share(answerable, "names_product"),
            "unanswerable_valid": share(unanswerable, "valid"),
            "unanswerable_to_check": sum(row["valid"] is None for row in unanswerable)}
