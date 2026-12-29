"""B1 people pages: planted multi-hop bridges, and the scores of multi-hop, comparison, rewrites."""

import hashlib
import json
import sys
from pathlib import Path

import pytest

BENCHMARKS = Path(__file__).resolve().parents[1] / "tools" / "benchmarks"
if not BENCHMARKS.is_dir():
    pytest.skip("tools/ is not in this copy", allow_module_level=True)
sys.path.insert(0, str(BENCHMARKS))

from b1_corpus import build_corpus  # noqa: E402
from b1_hops import score_linked  # noqa: E402
from b1_run import linked_lines  # noqa: E402
from b1_score import numbers_of  # noqa: E402

from rag_titan.evaluation.generate import split_passages  # noqa: E402
from rag_titan.evaluation.generate.graph import passage_graph  # noqa: E402


@pytest.fixture(scope="module")
def corpus():
    return build_corpus(count=30, seed=3, catalogs=3, people=10)


def fingerprint(corpus):
    return hashlib.sha256(json.dumps(list(corpus), sort_keys=True).encode()).hexdigest()[:16]


def test_without_people_the_corpus_of_earlier_releases_is_unchanged():
    assert fingerprint(build_corpus(120, 7)) == "a18627c25d43f943"
    assert fingerprint(build_corpus(120, 7, catalogs=30)) == "499d2ccc05d2a7f0"


def test_every_designer_has_a_page_and_no_document_says_both_hops(corpus):
    documents, truth = corpus
    pages = {doc_id: text for doc_id, text in documents.items() if doc_id.startswith("people")}
    on_sheets = [f["values"][0] for f in truth["facts"] if f["attribute"] == "designer"
                 and "copy_of" not in f]
    assert set(truth["people"].values()) == set(on_sheets) and len(pages) <= 10
    assert max(on_sheets.count(person) for person in on_sheets) <= 3     # 30 products, 10 people
    for fact in truth["facts"]:
        sentence = documents[fact["doc_id"]][fact["start"]:fact["end"]]
        assert fact["entity"] in sentence and all(value in sentence for value in fact["values"])
        assert sentence.endswith(".") and sentence[0].isupper()
    # a catalog's changed copy may name someone without a page: that is no bridge
    assert {b["person"] for b in truth["bridges"]} <= set(truth["people"].values())
    assert len(truth["bridges"]) > len(on_sheets)                       # copies link too
    products = list(truth["entities"].values())
    assert not any(product in text for product in products for text in pages.values())
    sheets = [text for doc_id, text in documents.items() if doc_id.startswith("sheet")]
    assert not any("studio" in text for text in sheets)
    assert {b["sheet"] for b in truth["bridges"]} <= set(documents)


def test_the_passage_graph_links_a_sheet_to_its_designer_page(corpus):
    documents, truth = corpus
    passages = [p for name, text in sorted(documents.items()) for p in split_passages(name, text)]
    edges = passage_graph(passages)["edges"]
    bridged = {frozenset((passages[a]["doc_id"], passages[b]["doc_id"])) for a, b in
               (edge["pair"] for edge in edges)}
    page_of = {person: doc_id for doc_id, person in truth["people"].items()}
    found = [b for b in truth["bridges"] if frozenset((b["sheet"], page_of[b["person"]]))
             in bridged]
    assert len(found) >= len(truth["bridges"]) // 2           # most bridges are edges


def span(fact, documents):
    return {"doc_id": fact["doc_id"], "start": fact["start"], "end": fact["end"],
            "quote": documents[fact["doc_id"]][fact["start"]:fact["end"]]}


def linked(task_type, facts, documents, question, answer, record_id="g-0001", **extra):
    return {"id": record_id, "task_type": task_type, "question": question,
            "expected_answer": answer, "required_facts": [], "answerable": True,
            "expected_evidence": [span(fact, documents) for fact in facts], **extra}


def bridge_facts(truth):
    bridge = truth["bridges"][0]
    designer = next(f for f in truth["facts"] if f["attribute"] == "designer"
                    and f["entity"] == bridge["product"])
    studio = next(f for f in truth["facts"] if f.get("person") and f["attribute"] == "studio"
                  and f["entity"] == bridge["person"])
    other = next(f for f in truth["facts"] if f.get("person") and f["attribute"] == "studio"
                 and f["entity"] != bridge["person"])
    return designer, studio, other


def test_a_multi_hop_record_is_valid_only_on_a_planted_bridge(corpus):
    documents, truth = corpus
    designer, studio, other = bridge_facts(truth)
    city, person = studio["values"][0], studio["entity"]
    asked = f"In which town is the studio of the designer of the {designer['entity']}?"
    cases = [linked("multi_hop", [designer, studio], documents, asked, f"In {city}."),
             linked("multi_hop", [designer, studio], documents, f"Where is {person}'s studio?",
                    f"In {city}."),
             linked("multi_hop", [designer, other], documents, asked, f"In {city}."),
             linked("multi_hop", [designer, studio], documents, asked, "Somewhere north.")]
    intro = {"doc_id": designer["doc_id"], "start": 0, "end": 20,
             "quote": documents[designer["doc_id"]][:20]}            # a span with no fact
    cases.append({**cases[0], "expected_evidence": cases[0]["expected_evidence"] + [intro]})
    rows = [score_linked([case], documents, truth)["rows"][0] for case in cases]
    assert [row["valid"] for row in rows] == [True, False, False, False, False]
    assert "names the designer" in rows[1]["why"] and "not a planted bridge" in rows[2]["why"]
    assert "misses the page's value" in rows[3]["why"]


def test_a_comparison_needs_one_attribute_of_two_products_and_both_values(corpus):
    documents, truth = corpus
    weights = [f for f in truth["facts"] if f["attribute"] == "weight" and "copy_of" not in f]
    a, b = weights[:2]
    both = f"{a['values'][0]} grams against {b['values'][0]} grams."
    good = linked("comparison", [a, b], documents, "Which is heavier?", both)
    one = linked("comparison", [a], documents, "Which is heavier?", both)
    half = linked("comparison", [a, b], documents, "Which is heavier?", f"{a['values'][0]}.")
    oks = [score_linked([r], documents, truth)["numbers"]["comparison_ok"] for r in (good, one,
                                                                                    half)]
    assert oks == [(1, 1), (0, 1), (0, 1)]


def test_a_rewrite_must_keep_the_labels_of_its_original(corpus):
    documents, truth = corpus
    designer, studio, _ = bridge_facts(truth)
    source = linked("fact", [studio], documents, "Where is the studio?", "In it.", "g-0001")
    kept = {**source, "id": "g-0002", "question": "studio where", "style": "keyword",
            "provenance": {"variant_of": "g-0001"}}
    changed = {**kept, "id": "g-0003", "expected_answer": "Elsewhere."}
    orphan = {**kept, "id": "g-0004", "provenance": {"variant_of": "g-0099"}}
    numbers = score_linked([source, kept, changed, orphan], documents, truth)["numbers"]
    assert numbers["rewrites_kept"] == (1, 3)


def test_multi_hop_rows_have_their_own_number_and_report_lines():
    rows = [{"task_type": "multi_hop", "answer_ok": False, "evidence_ok": True,
             "names_product": True},
            {"task_type": "fact", "answer_ok": True, "evidence_ok": True, "names_product": True}]
    assert numbers_of(rows)["answer_precision"] == (1, 1)
    scores = {"rows": [{"id": "g-0002", "question": "q?", "valid": False, "why": "no bridge"}],
              "numbers": {"multi_hop_valid": (9, 10), "comparison_ok": (2, 2),
                          "rewrites_kept": (5, 5)}}
    lines = linked_lines(scores, {"styles": {"natural": 7}, "top_ups": 1, "hardened": 2})
    assert lines[0] == "Multi-hop validity: 9/10 = 90.0% (target 90%) ok"
    assert lines[-1] == "  look at g-0002: q? -> no bridge" and linked_lines(None, {}) == []
