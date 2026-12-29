"""B1 multi-hop scoring beyond planted bridges: hops whose answer the truth makes unique."""

import sys
from pathlib import Path

import pytest

BENCHMARKS = Path(__file__).resolve().parents[1] / "tools" / "benchmarks"
if not BENCHMARKS.is_dir():
    pytest.skip("tools/ is not in this copy", allow_module_level=True)
sys.path.insert(0, str(BENCHMARKS))

from b1_corpus import build_corpus  # noqa: E402
from b1_hops import multi_hop_row, true_values_of  # noqa: E402

DOCUMENTS, TRUTH = build_corpus(120, 7, catalogs=30)[:2]
TRUE = true_values_of(TRUTH)
BY_DOC = {}
for _fact in TRUTH["facts"]:
    BY_DOC.setdefault(_fact["doc_id"], []).append(_fact)
SHEETS = [f for f in TRUTH["facts"] if not f.get("copy_of")]


def span(fact):
    return {"doc_id": fact["doc_id"], "start": fact["start"], "end": fact["end"],
            "quote": DOCUMENTS[fact["doc_id"]][fact["start"]:fact["end"]]}


def holders(fact, kind_only):
    kind = fact["entity"].split()[-1]
    return {e for (e, a), v in TRUE.items() if a == fact["attribute"] and v == fact["values"]
            and (not kind_only or e.split()[-1] == kind)}


def row(first, last, question, answer):
    record = {"question": question, "expected_answer": answer,
              "expected_evidence": [span(first), span(last)]}
    return multi_hop_row(record, DOCUMENTS, BY_DOC, TRUE)


def test_an_attribute_hop_with_one_possible_product_is_valid():
    one = next(f for f in SHEETS if holders(f, True) == {f["entity"]})
    other = next(f for f in SHEETS if f["entity"] == one["entity"] and f is not one)
    kind = one["entity"].split()[-1]
    answer = f"It is {' and '.join(other['values'])}."
    assert row(one, other, f"What about the {kind} with that value?", answer)["valid"]
    assert not row(one, other, f"What about the {one['entity']}?", answer)["valid"]   # named
    assert not row(one, other, f"What about the {kind}?", "No idea.")["valid"]


def test_an_attribute_hop_two_products_of_the_kind_fit_is_not_valid():
    one = next(f for f in SHEETS if len(holders(f, True)) > 1)
    other = next(f for f in SHEETS if f["entity"] == one["entity"] and f is not one)
    answer = f"It is {' and '.join(other['values'])}."
    assert row(one, other, "What about the one with that value?", answer)["why"].startswith(
        "not a planted bridge")


def test_a_same_value_hop_is_valid_when_only_the_two_products_share_it():
    pairs = [(a, b) for a in SHEETS for b in SHEETS if a["entity"] < b["entity"]
             and a["attribute"] == b["attribute"] and a["values"] == b["values"]]
    one, other = next((a, b) for a, b in pairs if holders(a, False) == {a["entity"],
                                                                         b["entity"]})
    assert row(one, other, "What has the same value?", f"The {other['entity']}.")["valid"]
    assert not row(one, other, "What has the same value?", "Another one.")["valid"]
    one, other = next((a, b) for a, b in pairs if len(holders(a, False)) > 2)
    assert not row(one, other, "What has the same value?", f"The {other['entity']}.")["valid"]


def test_a_hop_on_a_changed_copy_is_not_valid_and_copies_are_not_the_truth():
    copy = next(f for f in TRUTH["facts"] if f.get("copy_of") and
                TRUE[(f["entity"], f["attribute"])] != f["values"])
    other = next(f for f in SHEETS if f["entity"] == copy["entity"] and
                 f["attribute"] != copy["attribute"])
    result = row(copy, other, "What about the one with that value?", " ".join(other["values"]))
    assert result == {"valid": False, "bridge": None, "why": "it is built on a changed copy"}
    assert len(TRUE) == len(SHEETS)
